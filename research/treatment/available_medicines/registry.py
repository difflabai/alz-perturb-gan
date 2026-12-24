"""Fetch public registration records into a private cache. Keep only IDs and hashes in Git."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

QUERIES = {
    "ad": "Alzheimer Disease",
    "mci": "Mild Cognitive Impairment",
    "copd": "Pulmonary Disease, Chronic Obstructive",
    "bone": "Osteoporosis",
}
FILTER = "AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED AND AREA[HasResults]true"
URL = "https://clinicaltrials.gov/api/v2"
HERE = Path(__file__).resolve().parent


def session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util import Retry

    s = requests.Session()
    s.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=5, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504)
            )
        ),
    )
    return s


def get(s, path, params=None):
    r = s.get(f"{URL}/{path}", params=params, timeout=(20, 120))
    r.raise_for_status()
    return r.json()


def save_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not rows:
        raise ValueError("Empty output")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def canonical(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def identity(record):
    name = record["protocolSection"]["identificationModule"]["nctId"]
    check(re.fullmatch("NCT[0-9]{8}", name), "Unexpected trial ID")
    return name


def summary(study):
    p = study["protocolSection"]
    design = p["designModule"]
    return {
        "nct_id": identity(study),
        "last_update": p["statusModule"]["lastUpdatePostDateStruct"]["date"],
        "allocation": design.get("designInfo", {}).get("allocation", ""),
        "has_results": study.get("hasResults", False),
        "protocol_sha256": digest(p),
        "results_sha256": digest(study.get("resultsSection", {})),
    }


def archive(cache, study):
    file = cache / (identity(study) + ".json")
    if file.exists():
        check(
            summary(json.loads(file.read_text())) == summary(study),
            f"Study changed: {file.stem}. Start in a new cache.",
        )
    else:
        file.write_bytes(canonical(study))


def load(cache, name):
    check(re.fullmatch("NCT[0-9]{8}", name), "Invalid ID")
    q = json.loads((cache / (name + ".json")).read_bytes())
    check(identity(q) == name, "Incorrect registration")
    return q


def search(cache, folder):
    cache.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    s = session()
    version = get(s, "version")
    print(version, flush=True)
    members = {}
    for code, term in QUERIES.items():
        params = {
            "query.cond": term,
            "filter.advanced": FILTER,
            "countTotal": "true",
            "pageSize": 50,
        }
        seen = set()
        expected = None
        while True:
            q = get(s, "studies", params)
            if expected is None:
                expected = q["totalCount"]
            for study in q["studies"]:
                name = identity(study)
                check(name not in seen, "Duplicate within query")
                seen.add(name)
                check(
                    study["hasResults"]
                    and summary(study)["allocation"] == "RANDOMIZED",
                    "Unexpected trial",
                )
                archive(cache, study)
                members.setdefault(name, []).append(code)
            if not q.get("nextPageToken"):
                break
            params["pageToken"] = q["nextPageToken"]
            time.sleep(0.28)
        check(len(seen) == expected, "Incomplete registry data")
        print(code, len(seen), flush=True)
    check(version == get(s, "version"), "Snapshot changed during retrieval")
    (folder / "version.json").write_text(json.dumps(version, indent=2) + "\n")
    rows = [
        dict(**summary(load(cache, name)), queries="|".join(codes))
        for name, codes in sorted(members.items())
    ]
    save_csv(folder / "registry.csv", rows)
    print("Unique", len(rows))


def individual(cache, names, folder):
    cache.mkdir(parents=True, exist_ok=True)
    s = session()
    rows = []
    for name in sorted(set(names)):
        check(re.fullmatch("NCT[0-9]{8}", name), "Invalid registration")
        if not (cache / (name + ".json")).is_file():
            study = get(s, "studies/" + name)
            check(identity(study) == name, "Study ID changed")
            archive(cache, study)
            time.sleep(0.35)
        rows.append(summary(load(cache, name)))
    save_csv(folder / "additional.csv", rows)


def verify(cache, folder):
    n = 0
    for file in ["registry.csv", "additional.csv"]:
        if file == "additional.csv" and not (folder / file).exists():
            continue
        for row in read_csv(folder / file):
            trial = load(cache, row["nct_id"])
            for k, val in summary(trial).items():
                check(str(val) == row[k], f"Version mismatch {row['nct_id']} {k}")
            n += 1
    print("Verified", n, "registration rows")


def retrieve(cache, folder, panels_only):
    """Fetch by pinned IDs, rejecting changes without replacing the dated tables."""
    keep = None
    if panels_only:
        with (HERE / "groups.tsv").open(encoding="utf-8", newline="") as f:
            keep = {r["nct_id"] for r in csv.DictReader(f, delimiter="\t")}
    targets = {
        r["nct_id"]: r
        for source in ("registry.csv", "additional.csv")
        for r in read_csv(folder / source)
    }
    if keep is not None:
        check(keep <= set(targets), "Unknown panel ID")
    cache.mkdir(parents=True, exist_ok=True)
    s = session()
    changed = []
    for name in sorted(keep if keep is not None else targets):
        check(re.fullmatch("NCT[0-9]{8}", name), "Invalid registration")
        if (cache / (name + ".json")).exists():
            trial = load(cache, name)
        else:
            trial = get(s, "studies/" + name)
            check(identity(trial) == name, "Unexpected registration")
            time.sleep(0.33)
        if any(str(v) != targets[name][k] for k, v in summary(trial).items()):
            changed.append(name)
        else:
            archive(cache, trial)
    check(not changed, "Dated record required for " + ", ".join(changed))
    print("Verified panel" if panels_only else "Verified all registered IDs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "operation", choices=("search", "additional", "verify", "retrieve", "panel")
    )
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=HERE / "tables")
    p.add_argument("--ids", nargs="+")
    args = p.parse_args()
    if args.operation == "search":
        search(args.cache, args.tables)
    elif args.operation == "verify":
        verify(args.cache, args.tables)
    elif args.operation in ("panel", "retrieve"):
        retrieve(args.cache, args.tables, args.operation == "panel")
    else:
        if not args.ids:
            p.error("additional requires --ids")
        individual(args.cache, args.ids, args.tables)
