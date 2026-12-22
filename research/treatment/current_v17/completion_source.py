"""Freeze the old choices and index the public trial reports used for the flow audit."""

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

from outside_search import HERE, STUDY, canonical, get, rows, save, stamp, write
from responder_fetch import FIELDS

OUT = HERE / "completion"
PANELS = ("everyday", "comparators")
DATA = OUT / "sources.csv"
LISTS = OUT / "lists.csv"
INFO = OUT / "sources.json"
INPUT = {
    "alz": "full_decoder/graded.csv.gz",
    "copd": "comparators/graded.csv.gz",
    "osteo": "formation/choices.csv",
}[STUDY]
VERSION = {"apiVersion": "2.0.5", "dataTimestamp": "2026-12-21T10:00:04"}


def records():
    studies = {}
    for panel in PANELS:
        for name, path in [
            ("protocol", panel + "/protocols.csv"),
            ("choice", panel + "_choices.csv"),
            ("result", panel + "/results.csv"),
            ("harms", panel + "/harms.csv"),
            ("population", panel + "/population.csv"),
        ]:
            items = rows(HERE / path)
            for item in items:
                entry = studies.setdefault(item["trial"], {"panel": panel})
                if entry["panel"] != panel or name in entry:
                    raise ValueError("Trial does not have a unique comparison")
                entry[name] = item
    if len(studies) != {"copd": 103, "alz": 92, "osteo": 25}[STUDY] or any(
        len(v) != 6 for v in studies.values()
    ):
        raise ValueError("Missing input")
    return dict(sorted(studies.items()))


def choices():
    # Read the exact archived preferences. Do not use participant flow or recompute ties.
    result = []
    if STUDY == "osteo":
        for r in rows(HERE / INPUT):
            if r["tissue"] not in {"formation", "breakdown"}:
                continue
            if r["choice"] not in {r["first"], r["second"]}:
                raise ValueError("Unresolved paired choice")
            result.append(
                {
                    "method": r["tissue"] + "_" + r["method"],
                    "trial": r["trial"],
                    "drug": r["choice"],
                    "side": "left" if r["first"] == r["choice"] else "right",
                    "rank": 1,
                    "picked": True,
                }
            )
    else:
        prefix, panel, n, k = (
            ("decoded_", "daily", 39, 4)
            if STUDY == "alz"
            else ("balanced_", "both-molecule", 6, 3)
        )
        with gzip.open(HERE / INPUT, "rt", encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        for method in [prefix + x for x in ("generated", "direct", "projected")] + [
            "enrolled"
        ]:
            block = [r for r in data if r["panel"] == panel and r["method"] == method]
            if (
                sorted(int(r["rank"]) for r in block) != list(range(1, n + 1))
                or len({r["trial"] for r in block}) != n
            ):
                raise ValueError("Unexpected candidate list")
            for r in block:
                picked = int(r["rank"]) <= k
                if r["picked"] != str(picked) or float(r["share"]) != int(picked):
                    raise ValueError("Check archived cutoff")
                result.append(
                    {
                        "method": method,
                        "trial": r["trial"],
                        "drug": r["drug"],
                        "side": "left",
                        "rank": int(r["rank"]),
                        "picked": picked,
                    }
                )
    roster = records()
    sets = {}
    for r in result:
        v = roster[r["trial"]]["result"]
        if r["drug"] != v["drug" if r["side"] == "left" else "right"]:
            raise ValueError("Check choice against protocol")
        sets.setdefault(r["method"], set()).add(r["trial"])
    if (
        len(sets) != (6 if STUDY == "osteo" else 4)
        or len({frozenset(g) for g in sets.values()}) != 1
    ):
        raise ValueError("Different candidate sets")
    return result


def source(root, trial, meta):
    path = root / (trial + ".json")
    s = json.loads(path.read_bytes())
    p = s["protocolSection"]
    if (
        p["identificationModule"]["nctId"] != trial
        or not s.get("hasResults")
        or (
            p["statusModule"]["lastUpdatePostDateStruct"]["date"]
            != meta["protocol"]["updated"]
        )
        or p["designModule"]["designInfo"].get("allocation") != "RANDOMIZED"
    ):
        raise ValueError("Source mismatch " + trial)
    return s


def manifest():
    names = [
        "completion_source.py",
        "COMPLETION_PLAN.md",
        "responder_fetch.py",
        "outside_search.py",
        INPUT,
        *[p + "_choices.csv" for p in PANELS],
        *[
            p + "/" + f + ".csv"
            for p in PANELS
            for f in ("protocols", "results", "harms", "population")
        ],
    ]
    return {
        "study": STUDY,
        "files": {q: stamp(HERE / q) for q in names},
        "sources": stamp(DATA),
        "lists": stamp(LISTS),
        "fields": FIELDS,
        "version": VERSION,
    }


def frozen():
    if json.loads(INFO.read_bytes()) != manifest():
        raise ValueError("Changed reports or input selection")
    return records()


def archive(root, check, download=False):
    if root.resolve().is_relative_to(HERE.parents[2]) or (download and not check):
        raise ValueError("Use a separate data directory and check downloads")
    data = []
    for trial, meta in records().items():
        path = root / (trial + ".json")
        if download and not path.is_file():
            root.mkdir(parents=True, exist_ok=True)
            payload = canonical(get("studies/" + trial, {"fields": FIELDS}))
            if stamp_payload(payload) != next(
                r["sha256"] for r in rows(DATA) if r["trial"] == trial
            ):
                raise ValueError(
                    "Changed upstream record, use the pinned version for " + trial
                )
            path.write_bytes(payload)
            time.sleep(0.5)
        source(root, trial, meta)
        data.append(
            {
                "trial": trial,
                "panel": meta["panel"],
                "updated": meta["protocol"]["updated"],
                "sha256": stamp(path),
                "url": "https://clinicaltrials.gov/study/" + trial + "?tab=results",
            }
        )
    save(DATA, data, check)
    save(LISTS, choices(), check)
    write(
        INFO, (json.dumps(manifest(), indent=2, sort_keys=True) + "\n").encode(), check
    )
    frozen()
    print(len(data), "archived comparisons verified")


def stamp_payload(b):
    from hashlib import sha256

    return sha256(b).hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    archive(a.root, a.check, a.download)
