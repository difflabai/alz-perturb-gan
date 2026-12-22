"""Screen archived trial labels without using numerical event counts."""

import argparse
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import diabetes_infer as p
require_local(p)
P, HERE, D = p.P, p.HERE, p.D
PAGES = HERE.parent / "trial_events/pages.csv"
DATE = "2026-12-17T10:00:07"
PLAN = p.PLAN
LOCK = P / "arms.json"
TABLES = ("screen", "arms")
INCLUDE = {
    "NCT00642278": [
        "canagliflozin",
        "sitagliptin",
        "1+2+3+4+5",
        "6",
        "All five parallel doses at 12 weeks",
    ],
    "NCT01059825": [
        "ertugliflozin",
        "sitagliptin",
        "1+2+3+4",
        "5",
        "Four parallel doses, exclude run-in",
    ],
    "NCT01106677": [
        "canagliflozin",
        "sitagliptin",
        "5+6",
        "7",
        "Full 52 weeks only, exclude switch group",
    ],
    "NCT01137812": [
        "canagliflozin",
        "sitagliptin",
        "0",
        "1",
        "Continue shared background",
    ],
    "NCT01177813": [
        "empagliflozin",
        "sitagliptin",
        "1+2",
        "3",
        "Masked groups only, exclude open label",
    ],
    "NCT01422876": [
        "empagliflozin",
        "linagliptin",
        "2+3",
        "4",
        "Exclude the two combination arms",
    ],
    "NCT01606007": [
        "dapagliflozin",
        "saxagliptin",
        "1",
        "0",
        "Single additions to metformin",
    ],
    "NCT02099110": [
        "ertugliflozin",
        "sitagliptin",
        "0+1",
        "2",
        "Exclude the two combination arms",
    ],
    "NCT02532855": [
        "dapagliflozin",
        "sitagliptin",
        "1",
        "0",
        "Compare the two treatment strategies over 24 weeks",
    ],
    "NCT02681094": [
        "dapagliflozin",
        "saxagliptin",
        "1",
        "2",
        "Single additions to metformin",
    ],
    "NCT03115112": [
        "bexagliflozin",
        "sitagliptin",
        "0",
        "1",
        "Single additions to metformin",
    ],
}
EXCLUDE = {
    "NCT01999218": "Glimepiride comparator",
    "NCT01368081": "Empagliflozin in both groups",
    "NCT02471404": "Adding saxagliptin to dapagliflozin or comparing with glimepiride",
    "NCT02489968": "Empagliflozin as background treatment",
    "NCT00984867": "DPP-4 inhibitor as background treatment",
    "NCT01106651": "Canagliflozin against placebo",
    "NCT01778049": "Empagliflozin as background treatment",
    "NCT01081834": "Placebo group switched later to sitagliptin",
    "NCT01734785": "The empagliflozin arms also received linagliptin",
    "NCT02036515": "Ertugliflozin against placebo",
    "NCT02284893": "The dapagliflozin arm also received saxagliptin",
    "NCT02547935": "No separate saxagliptin arm",
    "NCT02419612": "Dapagliflozin plus saxagliptin against glimepiride",
    "NCT01106690": "Placebo group switched later to sitagliptin",
    "NCT01646320": "Saxagliptin as background treatment",
    "NCT01619059": "Dapagliflozin as background treatment",
}
HISTORY = (HERE / "metabolic/arms.csv", HERE / "additional/groups.csv")
LEFT, RIGHT = (
    re.compile(
        r"\b(\w*gliflozin|jardiance|farxiga|invokana|steglatro|forxiga|sodium.glucose|sglt|sglt2i?\b)"
    ),
    re.compile(r"\b(\w*gliptin|januvia|tradjenta|onglyza|nesina|dpp.?(4|iv))"),
)


def source(root):
    if json.loads((root / "version.json").read_text()) != {
        "apiVersion": "2.0.5",
        "dataTimestamp": DATE,
    }:
        raise ValueError("Different set of labels")
    seen = set()
    with PAGES.open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            data = gzip.decompress((root / r["page"]).read_bytes())
            if hashlib.sha256(data).hexdigest() != r["sha256"]:
                raise ValueError("Changed registry page")
            trials = json.loads(data)["studies"]
            if len(trials) != int(r["studies"]):
                raise ValueError("Study count")
            for t in trials:
                trial = t["protocolSection"]["identificationModule"]["nctId"]
                if trial in seen:
                    raise ValueError("Repeated study")
                seen.add(trial)
                yield t
    if len(seen) != 40836:
        raise ValueError("Incomplete study scan")


def ids(text, n):
    v = [int(x) for x in text.split("+")]
    if len(set(v)) != len(v) or not all(0 <= k < n for k in v):
        raise ValueError("Repeated or invalid group")
    return v


def select(groups, left, right, a, b):
    aa, bb = ids(a, len(groups)), ids(b, len(groups))
    if set(aa) & set(bb) or len(bb) != 1:
        raise ValueError("Shared group")
    if [t["id"] for t in groups] != [f"EG{k:03}" for k in range(len(groups))]:
        raise ValueError("Unexpected groups")
    for indices, drug in ((aa, left), (bb, right)):
        for k in indices:
            label = groups[k]["title"].lower()
            if drug not in label and drug[:4] not in label.split():
                raise ValueError(f"Unexpected drug for {label}")
    out = {}
    for side, indices in (("first", aa), ("second", bb)):
        out[side + "_id"] = "+".join(groups[k]["id"] for k in indices)
        out[side + "_arm"] = " | ".join(groups[k]["title"] for k in indices)
    return out


def screen(root):
    earlier = [v for path in HISTORY for v in p.read(path).trial]
    if len(set(earlier)) != 97:
        raise ValueError("Previous roster changed")
    screen = []
    arms = []
    for row in source(root):
        s = row["protocolSection"]
        key = s["identificationModule"]["nctId"]
        groups = (
            row.get("resultsSection", {})
            .get("adverseEventsModule", {})
            .get("eventGroups", [])
        )
        if len(groups) < 2:
            continue
        text = (str(s.get("armsInterventionsModule", {})) + " " + str(groups)).lower()
        if not LEFT.search(text) or not RIGHT.search(text):
            continue
        design = s["designModule"]
        n = design.get("enrollmentInfo", {}).get("count", 0)
        mask = design.get("designInfo", {}).get("maskingInfo", {}).get("masking", "")
        eligible = n >= 300 and mask not in ("", "NONE")
        keep = key in INCLUDE
        if eligible != (keep or key in EXCLUDE) or keep and key in EXCLUDE:
            raise ValueError("Unreviewed record " + key)
        reason = (
            INCLUDE[key][-1]
            if keep
            else EXCLUDE[key]
            if eligible
            else "Under 300 participants"
            if n < 300
            else "No masking"
        )
        note = s["identificationModule"]["briefTitle"]
        record = {
            "trial": key,
            "updated": s["statusModule"]["lastUpdatePostDateStruct"]["date"],
            "size": n,
            "mask": mask,
            "previous": key in earlier,
            "groups": len(groups),
            "selected": keep,
            "reason": reason,
        }
        screen.append(dict(**record, title=note))
        if not keep:
            continue
        left, right, a, b, _ = INCLUDE[key]
        if left not in p.SGLT or right not in p.DPP:
            raise ValueError("Unknown pair")
        arms.append(
            dict(
                **record, first=left, second=right, **select(groups, left, right, a, b)
            )
        )
    if (
        len(screen) != 49
        or len(arms) != 11
        or len({(r["first"], r["second"]) for r in arms}) != 7
        or sum(r["previous"] for r in arms) != 5
    ):
        raise ValueError("Registry assignment changed")
    return {
        k: pd.DataFrame(v).sort_values("trial")
        for k, v in zip(TABLES, (screen, arms), strict=True)
    }


def proof():
    source = [
        PLAN,
        PAGES,
        Path(__file__),
        p.REQUEST,
        *HISTORY,
        *(P / (k + ".csv") for k in TABLES),
    ]
    return {
        "project": D,
        "timestamp": DATE,
        "files": {str(k.relative_to(HERE.parent)): p.stamp(k) for k in source},
    }


def frozen():
    if json.loads(LOCK.read_text()) != proof():
        raise ValueError("Changed registry assignment")
    return p.read(P / "arms.csv")


def run(root, check):
    out = screen(root)
    for k, v in out.items():
        p.publish(P / (k + ".csv"), v, check)
    p.publish(LOCK, proof(), check)
    print(
        D, len(out["screen"]), "candidates", len(frozen()), "direct trials", flush=True
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
