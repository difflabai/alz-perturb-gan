"""Adapt the parallel registry download to the complementary randomized designs."""

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "direct_trials"))

from fetch import FILTER as PARALLEL_FILTER
from fetch import dump, get

FILTER = PARALLEL_FILTER.replace(
    "AND AREA[DesignInterventionModel]", "AND NOT AREA[DesignInterventionModel]"
)

FIELDS = (
    "NCTId,BriefTitle,HasResults,ConditionsModule,DesignAllocation,DesignInterventionModel,DesignInterventionModelDescription,PrimaryOutcomeTimeFrame,SecondaryOutcomeTimeFrame,"
    "DesignMasking,EnrollmentInfo,ArmsInterventionsModule,PrimaryOutcomeMeasure,"
    "SecondaryOutcomeMeasure,LastUpdatePostDate,CompletionDate,OverallStatus,MinimumAge,MaximumAge,StdAge"
)


def snapshot(home):
    home.mkdir(exist_ok=True, parents=True)
    v = get("version")
    version = home / "version.json"
    if version.is_file() and json.loads(version.read_text()) != v:
        raise ValueError("Registry update. Choose a new directory.")
    dump(v, version)
    return v


LABELS = (
    "NCTId,HasResults,LastUpdatePostDate,DesignAllocation,DesignInterventionModel,"
    "FlowGroup,BaselineGroupTitle,OutcomeMeasureTitle,OutcomeMeasureType,EventGroupTitle"
)


def search(home, labels=False):
    v = snapshot(home)
    root = home / ("labels" if labels else "protocols")
    root.mkdir(exist_ok=True)
    pg = 0
    ids = set()
    total = None
    params = {
        "filter.advanced": FILTER,
        "fields": LABELS if labels else FIELDS,
        "countTotal": "true",
        "pageSize": 500,
        "format": "json",
    }
    while True:
        path = root / f"page{pg:05d}.json"
        if not path.exists():
            res = get("studies?" + urllib.parse.urlencode(params))
            tmp = path.with_suffix(".tmp")
            dump(res, tmp)
            tmp.replace(path)
            time.sleep(0.65)
        res = json.loads(path.read_text())
        if total is None:
            total = res["totalCount"]
        if total != res.get("totalCount", total):
            raise ValueError("Changing denominator")
        for rec in res["studies"]:
            p = rec["protocolSection"]
            n = p["identificationModule"]["nctId"]
            info = p["designModule"]["designInfo"]
            if (
                n in ids
                or not rec.get("hasResults")
                or ("resultsSection" in rec and not labels)
                or info.get("allocation") != "RANDOMIZED"
                or info.get("interventionModel") == "PARALLEL"
            ):
                raise ValueError(n)
            ids.add(n)
        pg += 1
        if pg % 10 == 0:
            print(len(ids), total, flush=True)
        if "nextPageToken" not in res:
            break
        params["pageToken"] = res["nextPageToken"]
    if (
        len(ids) != total
        or len(list(root.glob("page*.json"))) != pg
        or v != get("version")
    ):
        raise ValueError("Incomplete registry snapshot")
    print(
        v,
        len(ids),
        hashlib.sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--labels", action="store_true")
    args = parser.parse_args()
    search(args.cache, args.labels)
