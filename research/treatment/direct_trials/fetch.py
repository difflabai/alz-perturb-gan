"""Fetch only publicly posted trial summaries from ClinicalTrials.gov."""

import argparse
import json
import time
import urllib.parse as url
import urllib.request as req
from pathlib import Path

from inventory import HOME, rows, setup

PROTOCOL = "NCTId,BriefTitle,HasResults,ConditionsModule,DesignModule,ArmsInterventionsModule,OutcomesModule,LastUpdatePostDate,ResultsFirstPostDate,StudyFirstPostDate,StartDate,PrimaryCompletionDate,CompletionDate,OverallStatus"
EFFECTS = "NCTId,LastUpdatePostDate,HasResults,ParticipantFlowModule,AdverseEventsModule,OutcomeMeasuresModule"
CONTEXT = "NCTId,LastUpdatePostDate,HasResults,EligibilityModule"
API = "https://clinicaltrials.gov/api/v2/"


def get(endpoint):
    for attempt in range(4):
        try:
            with req.urlopen(API + endpoint, timeout=50) as response:
                return json.load(response)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def dump(obj, path):
    path.write_text(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    )


def collect(ids, cache, kinds):
    cache.mkdir(exist_ok=True, parents=True)
    version = get("version")
    stamp = cache / "version.json"
    if stamp.is_file() and json.loads(stamp.read_text()) != version:
        raise ValueError("Use a fresh directory for the new snapshot")
    dump(version, stamp)
    ordered = sorted(ids)
    for i in range(0, len(ids), 20):
        for name, fields in kinds:
            root = cache / name
            root.mkdir(exist_ok=True)
            batch = [
                n for n in ordered[i : i + 20] if not (root / (n + ".json")).exists()
            ]
            if not batch:
                continue
            data = get(
                "studies?"
                + url.urlencode(
                    {
                        "format": "json",
                        "pageSize": 100,
                        "countTotal": "true",
                        "filter.ids": ",".join(batch),
                        "fields": fields,
                    }
                )
            )
            if data["totalCount"] != len(batch) or len(data["studies"]) != len(batch):
                raise ValueError("Missing trial record")
            for value in data["studies"]:
                key = value["protocolSection"]["identificationModule"]["nctId"]
                if key not in batch or not value["hasResults"]:
                    raise ValueError("Missing or duplicate result")
                batch.remove(key)
                dump(value, root / (key + ".json"))
        print(cache.name, min(i + 20, len(ids)), flush=True)
    if get("version") != version:
        raise ValueError("Snapshot changed")


QUERY = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer Disease"}
FILTER = (
    "AREA[HasResults]true AND AREA[StudyType]INTERVENTIONAL AND "
    "AREA[DesignAllocation]RANDOMIZED AND AREA[DesignInterventionModel]PARALLEL"
)


def download(study, root):
    root.mkdir(exist_ok=True, parents=True)
    params = {
        "query.cond": QUERY[study],
        "filter.advanced": FILTER,
        "fields": PROTOCOL,
        "countTotal": "true",
        "pageSize": 100,
        "format": "json",
    }
    found = []
    count = None
    while True:
        data = get("studies?" + url.urlencode(params))
        if count is None:
            count = data["totalCount"]
        for r in data["studies"]:
            ps = r["protocolSection"]
            n = ps["identificationModule"]["nctId"]
            info = ps["designModule"]["designInfo"]
            if (
                "resultsSection" in r
                or n in found
                or not r.get("hasResults")
                or info["allocation"] != "RANDOMIZED"
                or info["interventionModel"] != "PARALLEL"
            ):
                raise ValueError("Invalid protocol")
            dump(r, root / (n + ".json"))
            found.append(n)
        if "nextPageToken" not in data:
            break
        params["pageToken"] = data["nextPageToken"]
    if len(found) != count or {p.stem for p in root.glob("*.json")} != set(found):
        raise ValueError("Check cached study set")
    print(study, len(found), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument(
        "--snapshot", action="store_true", help="Require the original API data version."
    )
    args = p.parse_args()
    study, _, _, _, linked = setup()
    version = get("version")
    if (
        args.snapshot
        and version["dataTimestamp"] != rows(HOME / "search.csv")[0]["snapshot"]
    ):
        raise ValueError(
            "Registry release changed. Keep the archived evidence, use a fresh directory for any update."
        )
    target = args.cache / "expanded_protocols"
    target.mkdir(exist_ok=True, parents=True)
    stamp = target / "version.json"
    if stamp.exists() and json.loads(stamp.read_text()) != version:
        raise ValueError("Use an empty directory for a new release")
    dump(version, stamp)
    download(study, target / study)
    collect({n for n, k in linked}, args.cache / "trials138", [("protocol", PROTOCOL)])
    # Only download effects for the frozen roster, even on a newer release.
    collect(
        {r["trial"] for r in rows(HOME / "matches.csv")},
        args.cache / "trials218",
        [("protocol", PROTOCOL), ("results", EFFECTS), ("context", CONTEXT)],
    )
    if get("version") != version:
        raise ValueError("Changed registry release")


if __name__ == "__main__":
    main()
