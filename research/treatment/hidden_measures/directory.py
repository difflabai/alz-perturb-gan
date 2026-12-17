"""Index aggregate clinical report labels. No structured outcome measurements."""

import argparse
import json
import sys
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "other_trials"))
from protocols import FILTER, dump, get, snapshot

SCOPE = FILTER.split(" AND AREA[DesignInterventionModel]")[0]
COLUMNS = (
    "NCTId,HasResults,BriefTitle,LastUpdatePostDate,ConditionsModule,DesignAllocation,"
    "DesignInterventionModel,DesignMasking,EnrollmentInfo,ArmsInterventionsModule,"
    "OutcomesModule,MinimumAge,MaximumAge,StdAge,OverallStatus,CompletionDate,"
    "FlowGroupTitle,OutcomeGroupTitle,OutcomeMeasureTitle,OutcomeMeasureType,"
    "OutcomeMeasureDescription,OutcomeMeasureUnitOfMeasure,OutcomeMeasureTimeFrame,"
    "OutcomeClassTitle,OutcomeCategoryTitle,OutcomeMeasureReportingStatus"
)


def check(z):
    p = z["protocolSection"]
    n = p["identificationModule"]["nctId"]
    if (
        not z.get("hasResults")
        or p["designModule"]["designInfo"]["allocation"] != "RANDOMIZED"
    ):
        raise ValueError(n)
    for out in outcomes(z):
        if "denoms" in out or "analyses" in out:
            raise ValueError("unmasked results")
        for section in out.get("classes", []):
            if "denoms" in section or any(
                "measurements" in a for a in section.get("categories", [])
            ):
                raise ValueError("unmasked results")
    return n


def outcomes(z):
    return (
        z.get("resultsSection", {})
        .get("outcomeMeasuresModule", {})
        .get("outcomeMeasures", [])
    )


def collect(base, size, check_only=False):
    stamp = (
        json.loads((base / "version.json").read_text())
        if check_only
        else snapshot(base)
    )
    root = base / "labels"
    root.mkdir(exist_ok=True)
    params = {
        "filter.advanced": SCOPE,
        "fields": COLUMNS,
        "countTotal": "true",
        "pageSize": size,
        "format": "json",
    }
    seq = 0
    n_ids = set()
    while True:
        path = root / f"batch{seq:04d}.json"
        if not path.exists() and not check_only:
            state = get("studies?" + urllib.parse.urlencode(params))
            tmp = path.with_suffix(".tmp")
            dump(state, tmp)
            tmp.replace(path)
            time.sleep(0.85)
        data = json.loads(path.read_text())
        if not seq:
            total = data["totalCount"]
        if total != data.get("totalCount", total):
            raise ValueError("registry changed")
        for study in data["studies"]:
            n = check(study)
            if n in n_ids:
                raise ValueError("duplicate trial")
            n_ids.add(n)
        seq += 1
        if seq % 10 == 0:
            print(len(n_ids), total, flush=True)
        if "nextPageToken" not in data:
            break
        params["pageToken"] = data["nextPageToken"]
    if not check_only and snapshot(base) != stamp:
        raise ValueError("new registry release")
    if total != len(n_ids) or seq != len(list(root.glob("batch*.json"))):
        raise ValueError("denominator")
    print(stamp, total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--size", type=int, default=300)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    collect(args.base, args.size, args.check)
