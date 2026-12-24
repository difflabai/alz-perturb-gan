"""Measure result posting in symmetric protocol-based cohorts at the original API date."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import registry as reg
import screen
from registry import HERE, check, read_csv, save_csv

FOLDER = HERE / "extension"
VINTAGE = json.loads((HERE / "tables/version.json").read_text())
FILTER = reg.FILTER.split(" AND AREA[HasResults]")[0]
FIELDS = (
    "NCTId,HasResults,OverallStatus,EnrollmentCount,EnrollmentType,LastUpdatePostDate,"
    "DesignAllocation,StudyType,PrimaryCompletionDate,PrimaryCompletionDateType,CompletionDate,"
    "InterventionName,InterventionOtherName,InterventionType,PrimaryOutcomeMeasure,SecondaryOutcomeMeasure,ResultsFirstPostDate"
)
EXTRA = {
    "fish_oil": r"fish[ -]?oil|omega[ -]?3|DHA|docosahexaenoic|eicosapentaenoic",
    "lipoic_acid": r"lipoic acid|thioctic acid",
    "melatonin": "melatonin|circadin",
    "resveratrol": "resveratrol",
    "benfotiamine": "benfotiamine",
    "b3": "nicotinamide|niacinamide",
    "losartan": "losartan|cozaar",
    "vitamin_k": r"phylloquinone|phytonadione|phytomenadione|vitamin k[ -]?[12]?|menatetr[ae]none|menaquinone",
    "memantine": "memantine|namenda|ebixa",
    "rivastigmine": "rivastigmine|exelon",
    "ginkgo": r"ginkgo|gingko|egb[ -]?761",
    "valproate": "valproate|valproic acid|divalproex",
    "glitazone": "pioglitazone|rosiglitazone",
    "cilostazol": "cilostazol",
    "riluzole": "riluzole",
    "levetiracetam": "levetiracetam|AGB101",
    "nicotine": "nicotine",
}
SNAPSHOT = "protocols.json"


def download(cache):
    cache.mkdir(exist_ok=True, parents=True)
    s = reg.session()
    check(
        reg.get(s, "version") == VINTAGE,
        "A later API cannot recreate the dated registry. Use a dated cache.",
    )
    merged = {}
    memberships = {}
    for code, name in reg.QUERIES.items():
        params = {
            "query.cond": name,
            "filter.advanced": FILTER,
            "pageSize": 150,
            "fields": FIELDS,
            "countTotal": "true",
        }
        seen = set()
        total = None
        while True:
            page = reg.get(s, "studies", params)
            if total is None:
                total = page["totalCount"]
            for r in page["studies"]:
                k = reg.identity(r)
                check(k not in seen, "Repeated ID")
                seen.add(k)
                check(
                    k not in merged or merged[k] == r, "Different records for same ID"
                )
                merged[k] = r
                memberships.setdefault(k, []).append(code)
            if not page.get("nextPageToken"):
                break
            params["pageToken"] = page["nextPageToken"]
            time.sleep(0.36)
        check(len(seen) == total, "Incomplete registration query")
        print(code, total, flush=True)
    check(reg.get(s, "version") == VINTAGE, "Registry changed")
    payload = {"version": VINTAGE, "records": merged, "queries": memberships}
    target = cache / SNAPSHOT
    if target.exists():
        check(
            json.loads(target.read_bytes()) == payload,
            "Cannot overwrite a different archive",
        )
    else:
        target.write_bytes(reg.canonical(payload))


def summarize_record(r, queries):
    d = r["protocolSection"]
    design = d["designModule"]
    check(
        design["studyType"] == "INTERVENTIONAL"
        and design["designInfo"]["allocation"] == "RANDOMIZED",
        "Unexpected design",
    )
    s = d["statusModule"]
    status = s["overallStatus"]
    completed = s.get("primaryCompletionDateStruct", {})
    date = completed.get("date", "")
    old = bool(
        completed.get("type") == "ACTUAL"
        and re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", date)
        and date[:7] <= "2024-11"
    )
    product = any(i["type"] in screen.PRODUCTS for i in screen.interventions(r))
    measures = d.get("outcomesModule", {})
    hits = {
        role: sorted(
            {
                t
                for m in measures.get(role + "Outcomes", [])
                for t in screen.match_endpoint(m.get("measure", ""), queries)
            }
        )
        for role in ("primary", "secondary")
    }
    names = " | ".join(n for i in screen.interventions(r) for n in screen.aliases(i))
    extra = sorted(
        k
        for k, v in EXTRA.items()
        if re.search("(?<![a-z])(?:" + v + ")(?![a-z])", names, re.IGNORECASE)
    )
    return {
        "nct_id": reg.identity(r),
        "queries": "|".join(queries),
        "status": status,
        "results": int(r["hasResults"]),
        "primary_completion": date,
        "old_actual": int(old),
        "product": int(product),
        "enrollment": design.get("enrollmentInfo", {}).get("count", ""),
        "enrollment_type": design.get("enrollmentInfo", {}).get("type", ""),
        "primary": "|".join(hits["primary"]),
        "secondary": "|".join(hits["secondary"]),
        "names": "|".join(screen.panel(r)),
        "additional_names": "|".join(extra),
    }


def in_window(r):
    return r["status"] == "COMPLETED" and int(r["old_actual"]) and int(r["product"])


def aggregate(rows):
    for code in [*reg.QUERIES, "unique"]:
        sel = [r for r in rows if code == "unique" or code in r["queries"].split("|")]
        window = [r for r in sel if in_window(r)]
        matched = [r for r in window if r["primary"] or r["secondary"]]
        for kind, sub in [
            ("all", sel),
            ("completed_product_in_window", window),
            (
                "terminated_product_in_window",
                [
                    r
                    for r in sel
                    if r["status"] == "TERMINATED"
                    and int(r["old_actual"])
                    and int(r["product"])
                ],
            ),
            ("completed_title", matched),
            ("completed_primary", [r for r in matched if r["primary"]]),
            ("completed_title_original_name", [r for r in matched if r["names"]]),
            (
                "completed_title_more_names",
                [r for r in matched if r["names"] or r["additional_names"]],
            ),
        ]:
            yes = sum(int(r["results"]) for r in sub)
            yield {
                "query": code,
                "selection": kind,
                "records": len(sub),
                "posted": yes,
                "no_posting": len(sub) - yes,
                "percent_posted": f"{100 * yes / len(sub):.2f}" if sub else "",
            }


def check_overlap(rows):
    original = read_csv(HERE / "tables/registry.csv")
    linked = {r["nct_id"]: r["queries"] for r in rows if int(r["results"])}
    check(len({r["nct_id"] for r in rows}) == len(rows), "Duplicate registration")
    check(
        linked == {r["nct_id"]: r["queries"] for r in original}, "Different posted set"
    )
    counts = Counter(r["nct_id"] for r in rows if in_window(r))
    check(counts and max(counts.values()) == 1, "Duplicate in window")


def run(cache, folder):
    d = json.loads((cache / SNAPSHOT).read_text())
    check(d["version"] == VINTAGE, "Vintage")
    check(d["records"].keys() == d["queries"].keys(), "Membership")
    rows = []
    for k, r in sorted(d["records"].items()):
        check(k == reg.identity(r), "Identity")
        rows.append(summarize_record(r, d["queries"][k]))
    check_overlap(rows)
    save_csv(folder / "protocols.csv", rows)
    save_csv(folder / "coverage.csv", list(aggregate(rows)))
    (folder / "protocols.sha256").write_text(reg.digest(d) + "  " + SNAPSHOT + "\n")
    print("Posted set agrees with the four original queries.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=FOLDER)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    if a.download:
        download(a.cache)
    run(a.cache, a.tables)
