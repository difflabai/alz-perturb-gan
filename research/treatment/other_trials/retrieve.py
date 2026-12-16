"""Collect public aggregate measures for exactly the frozen study IDs."""

import argparse
import json
import time
import urllib.parse
from pathlib import Path

from protocols import HERE, dump, get, snapshot
from search import rows

UNIT = "NCTId,HasResults,LastUpdatePostDate,"
RESULTS = UNIT + "OutcomeMeasuresModule,ParticipantFlowModule,AdverseEventsModule"
CONTEXT = (
    UNIT
    + "EligibilityModule,ConditionsModule,BriefTitle,DesignModule,ArmsInterventionsModule,PrimaryOutcome,SecondaryOutcome,StartDate,PrimaryCompletionDate,CompletionDate,StudyFirstPostDate,ResultsFirstPostDate,OverallStatus"
)


def download(path, v, kind, fields, links):
    root = path / kind
    root.mkdir(exist_ok=True, parents=True)
    needed = sorted(k for k in links if not (root / (k + ".json")).exists())
    size = 12
    for i in range(0, len(needed), size):
        batch = needed[i : i + size]
        data = get(
            "studies?"
            + urllib.parse.urlencode(
                {
                    "filter.ids": ",".join(batch),
                    "pageSize": size,
                    "countTotal": "true",
                    "fields": fields,
                }
            )
        )
        if data["totalCount"] != len(batch) or len(data["studies"]) != len(batch):
            raise ValueError("Missing records")
        for rec in data["studies"]:
            ps = rec["protocolSection"]
            n = ps["identificationModule"]["nctId"]
            if (
                n not in batch
                or not rec.get("hasResults")
                or ps["statusModule"]["lastUpdatePostDateStruct"]["date"] != links[n]
            ):
                raise ValueError(n)
            batch.remove(n)
            tmp = root / (n + ".tmp")
            dump(rec, tmp)
            tmp.replace(root / (n + ".json"))
        time.sleep(0.5)
        if i % 120 == 0:
            print(kind, i, len(needed), flush=True)
    if get("version") != v:
        raise ValueError("Registry snapshot changed")


def collect(path, files):
    v = snapshot(path)
    if v != {"apiVersion": "2.0.5", "dataTimestamp": "2026-12-15T10:00:05"}:
        raise ValueError("Need the archived registry snapshot")
    links = {}
    for f in files:
        for x in rows(f):
            if links.setdefault(x["trial"], x["updated"]) != x["updated"]:
                raise ValueError(x["trial"])
    for k, fields in (("context", CONTEXT), ("results", RESULTS)):
        download(path, v, k, fields, links)
        for n, updated in links.items():
            rec = json.loads((path / k / (n + ".json")).read_text())
            ps = rec["protocolSection"]
            if (
                ps["identificationModule"]["nctId"] != n
                or ps["statusModule"]["lastUpdatePostDateStruct"]["date"] != updated
            ):
                raise ValueError(n)
    print(len(links), "records", v)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--lists", nargs="+", type=Path, default=[HERE / "frozen.csv"])
    a = p.parse_args()
    collect(a.cache, a.lists)
