"""Fetch posted adverse event results only for the locked trial IDs."""

import argparse
import gzip
import hashlib
import json
import time
import urllib.parse
from pathlib import Path

from collect_labels import get
from match_arms import HERE, STAMP, rows


def read(cache, n):
    b = gzip.decompress((cache / (n + ".json.gz")).read_bytes())
    return json.loads(b), hashlib.sha256(b).hexdigest()


def collect(cache, cohorts):
    def version():
        if get("version")["dataTimestamp"] != STAMP:
            raise ValueError("Different registry release. Do not combine snapshots.")

    version()
    cache.mkdir(parents=True, exist_ok=True)
    selected = {}
    for f in cohorts:
        for r in rows(f):
            if selected.setdefault(r["trial"], r["updated"]) != r["updated"]:
                raise ValueError("Dates disagree")
    ids = sorted(k for k in selected if not (cache / (k + ".json.gz")).is_file())
    print(len(ids), "to retrieve", flush=True)
    for start in range(0, len(ids), 35):
        batch = ids[start : start + 35]
        params = {
            "filter.ids": ",".join(batch),
            "pageSize": 100,
            "countTotal": "true",
            "fields": "NCTId,LastUpdatePostDate,AdverseEventsModule",
            "format": "json",
        }
        data = get("studies?" + urllib.parse.urlencode(params))
        assert data["totalCount"] == len(batch) and not data.get("nextPageToken"), (
            data.get("totalCount"),
            len(batch),
        )
        seen = set()
        for z in data["studies"]:
            p = z["protocolSection"]
            n = p["identificationModule"]["nctId"]
            assert n in batch and n not in seen
            seen.add(n)
            assert p["statusModule"]["lastUpdatePostDateStruct"]["date"] == selected[n]
            b = json.dumps(z, separators=(",", ":"), sort_keys=True).encode()
            f = cache / (n + ".json.gz")
            tmp = f.with_suffix(".part")
            tmp.write_bytes(gzip.compress(b, compresslevel=4, mtime=0))
            tmp.replace(f)
        assert seen == set(batch)
        if not start % 175:
            print(start, len(batch), flush=True)
        time.sleep(1.4)
    version()
    print("complete", len(selected))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("cohort", nargs="*", type=Path, default=[HERE / "cohort.csv"])
    a = p.parse_args()
    collect(a.directory, a.cohort)
