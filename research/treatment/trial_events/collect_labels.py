"""Collect trial arm and event labels only. Stop on a changed registry version."""

import argparse
import gzip
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://clinicaltrials.gov/api/v2/"
SCOPE = "AREA[HasResults]true AND AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED AND AREA[DesignInterventionModel]PARALLEL"
LABELS = "NCTId,BriefTitle,LastUpdatePostDate,OverallStatus,BriefSummary,ConditionsModule,DesignAllocation,DesignInterventionModel,DesignMasking,EnrollmentInfo,ArmsInterventionsModule,MinimumAge,MaximumAge,StdAge,EventsTimeFrame,EventsFrequencyThreshold,EventsDescription,EventGroupId,EventGroupTitle,EventGroupDescription,SeriousEventTerm,SeriousEventAssessmentType,OtherEventTerm,OtherEventAssessmentType"


def get(endpoint):
    for trial in range(7):
        try:
            with urllib.request.urlopen(API + endpoint, timeout=120) as f:
                return json.load(f)
        except OSError as exc:
            print(str(exc)[:158], flush=True)
            if trial == 6 or getattr(exc, "code", 0) == 400:
                if hasattr(exc, "read"):
                    print(exc.read()[:274])
                raise
            time.sleep(min(40, 3 * 2**trial))


def fetch(d, n, check=False):
    d.mkdir(exist_ok=True, parents=True)
    f = d / "version.json"
    version = json.loads(f.read_text()) if f.is_file() else get("version")
    if not check:
        assert version == get("version")
        f.write_text(json.dumps(version, sort_keys=True))
    params = {
        "filter.advanced": SCOPE,
        "fields": LABELS,
        "format": "json",
        "countTotal": "true",
        "pageSize": n,
    }
    ids = set()
    i = 0
    manifest = []
    while True:
        p = d / f"labels-{i:04}.json.gz"
        if not check and not p.is_file():
            data = get("studies?" + urllib.parse.urlencode(params))
            b = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
            tmp = p.with_suffix(".part")
            tmp.write_bytes(gzip.compress(b, compresslevel=4, mtime=0))
            tmp.replace(p)
            time.sleep(1.4)
        b = gzip.decompress(p.read_bytes())
        page = json.loads(b)
        if i == 0:
            total = page["totalCount"]
        assert page.get("totalCount", total) == total
        for r in page["studies"]:
            proto = r["protocolSection"]
            m = proto["designModule"]["designInfo"]
            k = proto["identificationModule"]["nctId"]
            assert (
                k not in ids
                and m["allocation"] == "RANDOMIZED"
                and m["interventionModel"] == "PARALLEL"
            )
            ids.add(k)
            ae = r.get("resultsSection", {}).get("adverseEventsModule", {})
            for group in ae.get("eventGroups", []):
                assert group.keys() <= {"id", "title", "description"}
            for name in ["seriousEvents", "otherEvents"]:
                assert all(
                    v.keys() <= {"term", "assessmentType"} for v in ae.get(name, [])
                )
        manifest.append((hashlib.sha256(b).hexdigest(), p.name, len(page["studies"])))
        i += 1
        if i % 10 == 1:
            print(i, len(ids), total, flush=True)
        if not page.get("nextPageToken"):
            break
        params["pageToken"] = page["nextPageToken"]
    assert len(ids) == total
    if not check:
        assert get("version") == version
    print(i, len(ids), version)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dir", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--size", type=int, default=400)
    a = p.parse_args()
    fetch(a.dir, a.size, a.check)
