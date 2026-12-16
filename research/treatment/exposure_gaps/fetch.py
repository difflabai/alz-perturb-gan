"""Search for measured parent exposures across indications."""

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://clinicaltrials.gov/api/v2/"
FIELDS = "NCTId,BriefTitle,HasResults,ConditionsModule,DesignModule,ArmsInterventionsModule,LastUpdatePostDate,ResultsFirstPostDate,StudyFirstPostDate,StartDate,CompletionDate,OverallStatus,MinimumAge,MaximumAge,Sex,HealthyVolunteers,OutcomeMeasuresModule"
FILTER = "AREA[HasResults]true AND AREA[StudyType]INTERVENTIONAL AND AREA[OutcomeSearch](Cmax OR peak OR maximum OR pharmacokinetics)"


def get(endpoint):
    for attempt in range(5):
        try:
            with urlopen(URL + endpoint, timeout=60) as r:
                return json.load(r)
        except HTTPError as e:
            if e.code < 500 and e.code != 429:
                raise
            if attempt == 4:
                raise
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep((attempt + 1) * 2)
    raise ValueError("Failed to obtain study data")


def emit(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )


def fetch(cache, roster):
    cache.mkdir(exist_ok=True, parents=True)
    version = get("version")
    stamp = cache / "version.json"
    if stamp.exists() and json.loads(stamp.read_text()) != version:
        raise ValueError("Registry snapshot changed")
    emit(stamp, version)

    def query(item):
        k, name = item
        path = cache / (k + ".json")
        if path.is_file():
            return
        params = {
            "query.intr": name,
            "filter.advanced": FILTER,
            "countTotal": "true",
            "fields": FIELDS,
            "pageSize": 30,
        }
        hits = {}
        total = None
        while True:
            obj = get("studies?" + urlencode(params))
            if total is None:
                total = obj["totalCount"]
            for r in obj["studies"]:
                n = r["protocolSection"]["identificationModule"]["nctId"]
                if n in hits or not r.get("hasResults"):
                    raise ValueError(n)
                hits[n] = r
            if not obj.get("nextPageToken"):
                break
            params["pageToken"] = obj["nextPageToken"]
        if len(hits) != total:
            raise ValueError(name)
        emit(path, hits)
        print(name, total, flush=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(query, roster.items()))
    if get("version") != version:
        raise ValueError("Snapshot drift")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--table", type=Path, default=ROOT / "roster.csv")
    args = p.parse_args()
    with args.table.open() as file:
        candidates = {r["key"]: r["name"] for r in csv.DictReader(file)}
    fetch(args.cache, candidates)


if __name__ == "__main__":
    main()
