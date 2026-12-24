"""Check first submission dates and registry article links. A citation need not report results."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import date
from pathlib import Path

import registry
from coverage_check import FOLDER, VINTAGE, in_window
from registry import check, read_csv, save_csv

FIELDS = (
    "NCTId,HasResults,StudyFirstSubmitDate,StudyFirstPostDate,ReferencePMID,ReferenceType,"
    "LastUpdatePostDate,StartDate,StartDateType,PrimaryCompletionDate,PrimaryCompletionDateType,ResultsFirstPostDate"
)
SNAPSHOT = "timing.json"


def subset(folder):
    return {
        r["nct_id"]: r
        for r in read_csv(folder / "protocols.csv")
        if in_window(r) and (r["primary"] or r["secondary"])
    }


def download(cache, folder):
    cache.mkdir(parents=True, exist_ok=True)
    s = registry.session()
    check(registry.get(s, "version") == VINTAGE, "Later API version")
    names = sorted(subset(folder))
    records = {}
    for i in range(0, len(names), 50):
        block = names[i : i + 50]
        page = registry.get(
            s,
            "studies",
            {"filter.ids": ",".join(block), "pageSize": 100, "fields": FIELDS},
        )
        found = [registry.identity(r) for r in page["studies"]]
        check(sorted(found) == block and not page.get("nextPageToken"), "Missing trial")
        records.update(zip(found, page["studies"], strict=True))
        time.sleep(0.36)
    check(registry.get(s, "version") == VINTAGE, "API changed during retrieval")
    save = cache / SNAPSHOT
    raw = registry.canonical(records)
    if save.exists():
        check(raw == save.read_bytes(), "Cached records changed")
    else:
        save.write_bytes(raw)


def timing(s, when):
    """Conservative ordering with incomplete dates. Within the same month is ambiguous."""
    if not when or not s or len(when) < 7:
        return "unknown"
    date.fromisoformat(s)
    if len(when) == 10:
        date.fromisoformat(when)
        return "after" if s > when else "by"
    if s[:7] == when:
        return "same_month"
    return "after" if s[:7] > when else "by"


def describe(r, info):
    p = r["protocolSection"]
    s = p["statusModule"]
    k = registry.identity(r)
    check(int(r["hasResults"]) == int(info["results"]), "Results changed")
    when = s["primaryCompletionDateStruct"]["date"]
    check(when == info["primary_completion"], "Completion changed")
    start = s.get("startDateStruct", {}).get("date", "")
    first = s.get("studyFirstSubmitDate", "")
    links = p.get("referencesModule", {}).get("references", [])

    def pmids(category):
        hits = {
            v.get("pmid") for v in links if v.get("type") == category and v.get("pmid")
        }
        check(all(re.fullmatch("[0-9]+", value) for value in hits), "Unexpected PMID")
        return "|".join(sorted(hits))

    return {
        "nct_id": k,
        "queries": info["queries"],
        "results": info["results"],
        "names": info["names"],
        "additional_names": info["additional_names"],
        "start": start,
        "first_submission": first,
        "primary_completion": when,
        "relative_to_start": timing(first, start),
        "relative_to_completion": timing(first, when),
        "pmids_results": pmids("RESULT"),
        "pmids_derived": pmids("DERIVED"),
    }


def run(cache, folder):
    records = json.loads((cache / SNAPSHOT).read_bytes())
    selected = subset(folder)
    check(records.keys() == selected.keys(), "Incomplete coverage")
    rows = []
    for k, r in sorted(records.items()):
        check(k == registry.identity(r), "Mismatched trial")
        rows.append(describe(r, selected[k]))
    save_csv(folder / "timing.csv", rows)
    (folder / "timing.sha256").write_text(
        registry.digest(records) + "  " + SNAPSHOT + "\n"
    )
    for key in (0, 1):
        group = [r for r in rows if int(r["results"]) == key]
        print(
            key,
            len(group),
            Counter(r["relative_to_completion"] for r in group),
            Counter(r["relative_to_start"] for r in group),
        )
        print(
            sum(bool(r["pmids_results"] or r["pmids_derived"]) for r in group),
            "with a results or derived link",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=FOLDER)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    if args.download:
        download(args.cache, args.tables)
    run(args.cache, args.tables)
