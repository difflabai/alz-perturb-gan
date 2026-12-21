"""Freeze a broad trial search using registered titles, without numerical results."""

import argparse
import csv
import json
import re
import time
from hashlib import sha256
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
OUT = HERE / "outside"
PRIOR = [HERE / d / "reports.csv" for d in ("everyday", "comparators")]
API = "https://clinicaltrials.gov/api/v2/"
QUERY = {
    "query.cond": "Alzheimer Disease OR Dementia OR Cognitive Impairment",
    "filter.advanced": "AREA[HasResults]true AND AREA[StudyType]INTERVENTIONAL",
    "fields": "NCTId,BriefTitle,HasResults,OutcomeMeasureTitle,OutcomeMeasureTimeFrame,OutcomeMeasureType,OutcomeGroupTitle,OutcomeClassTitle,StudyType,DesignAllocation,InterventionType,InterventionName,Condition",
    "countTotal": "true",
    "pageSize": 250,
}
X, Y = [
    "MMSE|ADAS.{0,8}(?:cog|J)|mini.mental|Alzheimer.{0,18}Assessment Scale.{0,21}Cognit",
    "ADCS[- ]*(?:i|b|mci|sev)?[- ]*ADL|Alzheimer.{0,25}Cooperative Study.{0,12}Activit|\\bDAD\\b|disability assess",
]
N, COUNT, OLD = [1470, 38, 92]
STUDY = "alz"
FILES = [*PRIOR, HERE / "OUTSIDE_PLAN.md", HERE / "outside_search.py"]
ID = OUT / "search.json"
SCREEN = OUT / "candidates.csv"


def stamp(f):
    return sha256(f.read_bytes()).hexdigest()


def get(endpoint, params):
    for i in range(4):
        response = requests.get(API + endpoint, params=params, timeout=90)
        if response.status_code not in [429, 500, 502, 503, 504]:
            break
        time.sleep(2 ** (i + 1))
    response.raise_for_status()
    return response.json()


def canonical(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":")).encode()


def search(folder):
    if folder.resolve().is_relative_to(HERE.parents[2]):
        raise ValueError("Use a separate data directory")
    folder.mkdir(parents=True, exist_ok=True)
    q = QUERY.copy()
    version = get("version", {})
    entries = []
    while True:
        page = get("studies", q)
        if not entries:
            total = page["totalCount"]
        entries.extend(page["studies"])
        if not page.get("nextPageToken"):
            break
        q["pageToken"] = page["nextPageToken"]
        time.sleep(0.6)
    if len(entries) != total or version != get("version", {}):
        raise ValueError("Registry updated during download")
    entries.sort(key=lambda s: s["protocolSection"]["identificationModule"]["nctId"])
    (folder / "query.json").write_text(
        json.dumps({"version": version, "params": QUERY})
    )
    (folder / "headings.json").write_bytes(canonical(entries))


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def screened(studies):
    known = {r["trial"] for f in PRIOR for r in rows(f)}
    ids = set()
    output = []
    for s in studies:
        p = s["protocolSection"]
        name = p["identificationModule"]
        trial = name["nctId"]
        if not re.fullmatch("NCT[0-9]{8}", trial) or trial in ids:
            raise ValueError("Unexpected or repeated ID")
        ids.add(trial)
        if trial in known:
            continue
        q = p["designModule"]
        if (
            q["studyType"] != "INTERVENTIONAL"
            or q.get("designInfo", {}).get("allocation") != "RANDOMIZED"
        ):
            continue
        treatment = p.get("armsInterventionsModule", {}).get("interventions", [])
        if not {z["type"] for z in treatment} & {
            "DRUG",
            "BIOLOGICAL",
            "DIETARY_SUPPLEMENT",
        }:
            continue
        items = (
            s.get("resultsSection", {})
            .get("outcomeMeasuresModule", {})
            .get("outcomeMeasures", [])
        )
        matched = [
            "|".join(
                str(i)
                for i, z in enumerate(items, 1)
                if re.search(regex, z["title"], re.IGNORECASE)
            )
            for regex in (X, Y)
        ]
        if all(matched):
            output.append(
                {
                    "trial": trial,
                    "first": matched[0],
                    "second": matched[1],
                    "heading": name["briefTitle"].replace("\n", " ").strip(),
                    "source": "https://clinicaltrials.gov/study/"
                    + trial
                    + "?tab=results",
                }
            )
    return output, len(known)


def write(f, v, check):
    if check:
        if f.read_bytes() != v:
            raise ValueError("Changed " + f.name)
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(v)


def save(path, items, check):
    import io

    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(items[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(items)
    write(path, buf.getvalue().encode(), check)


def identity():
    return {str(k.relative_to(HERE)): stamp(k) for k in [*FILES, SCREEN]}


def verify():
    info = json.loads(ID.read_bytes())
    t = rows(SCREEN)
    if (
        info["files"] != identity()
        or info["params"] != QUERY
        or len(t) != COUNT
        or info["total"] != N
        or info["excluded_panel_size"] != OLD
        or [x["trial"] for x in t] != sorted({x["trial"] for x in t})
    ):
        raise ValueError("Changed screen")
    return t, info


def run(folder, check, refresh):
    if not folder:
        if not check or refresh:
            raise ValueError("Provide the search cache")
        verify()
        return
    if refresh:
        search(folder)
    meta = json.loads((folder / "query.json").read_bytes())
    src = folder / "headings.json"
    entries = json.loads(src.read_bytes())
    data, n = screened(entries)
    if meta["params"] != QUERY or (len(entries), len(data), n) != (N, COUNT, OLD):
        raise ValueError("New records need a separate experiment")
    save(SCREEN, data, check)
    info = dict(
        **meta,
        total=len(entries),
        excluded_panel_size=n,
        screened=len(data),
        headings_sha256=stamp(src),
        files=identity(),
    )
    write(ID, (json.dumps(info, sort_keys=True, indent=2) + "\n").encode(), check)
    verify()
    print(N, COUNT, info["version"]["dataTimestamp"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("--refresh", action="store_true")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
