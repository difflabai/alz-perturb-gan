"""Recover trial-to-paper links without assuming an article reports an effect."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from io import StringIO
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "other_trials"))
from search import expansion, scan_terms, setup

STAMP = "2026-12-17T10:00:07"
DATA = HERE / "search.json.gz"
QUERIES = {"copd": ["copd"], "osteo": ["osteo", "low"], "alz": ["alz", "memory"]}
WORDS = {
    "copd": "COPD",
    "osteo": "Osteoporosis",
    "alz": "Alzheimer Disease",
    "low": "Osteopenia",
    "memory": "Mild Cognitive Impairment",
}
FILTER = "AREA[HasResults]false AND AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED AND AREA[OverallStatus](COMPLETED OR TERMINATED)"
FIELDS = "NCTId,BriefTitle,HasResults,Condition,InterventionName,InterventionOtherName,InterventionType,DesignAllocation,DesignInterventionModel,EnrollmentCount,OverallStatus,StartDate,PrimaryCompletionDate,CompletionDate,LastUpdatePostDate"
DETAIL = "NCTId,OrgStudyId,SecondaryId,NCTIdAlias,BriefTitle,OfficialTitle,HasResults,ConditionsModule,DesignModule,ArmsInterventionsModule,OutcomesModule,EligibilityModule,StatusModule,ReferencesModule"


def read(f):
    with (HERE / f).open(encoding="utf8", newline="") as fh:
        return list(csv.DictReader(fh))


def emit(f, rows, check):
    buf = StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    b = buf.getvalue().encode()
    if check:
        if b != (HERE / f).read_bytes():
            raise ValueError(f"Stale {f}")
    else:
        (HERE / f).write_bytes(b)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def packed(obj):
    return (
        json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def tools():
    d, _, _, terms, _ = setup()
    for r in expansion(False):
        terms[r["key"]].add(r["term"])
    return d, scan_terms(terms)


def archive(cache):
    d, match = tools()
    if json.loads((cache / "version.json").read_bytes())["dataTimestamp"] != STAMP:
        raise ValueError("Wrong release")
    trials = {}
    for q in QUERIES[d]:
        for n, r in json.loads((cache / (q + ".json")).read_bytes()).items():
            p = r["protocolSection"]
            s = p["statusModule"]
            dm = p["designModule"]
            di = dm["designInfo"]
            if (
                r["hasResults"]
                or p["identificationModule"]["nctId"] != n
                or di["allocation"] != "RANDOMIZED"
                or s["overallStatus"] not in ("COMPLETED", "TERMINATED")
            ):
                raise ValueError(n)
            if n in trials:
                if trials[n]["digest"] != digest(packed(r)):
                    raise ValueError(n)
                trials[n]["queries"].append(WORDS[q])
                continue
            t = trials[n] = {
                "queries": [WORDS[q]],
                "digest": digest(packed(r)),
                "updated": s["lastUpdatePostDateStruct"]["date"],
                "status": s["overallStatus"],
                "interventions": p.get("armsInterventionsModule", {}).get(
                    "interventions", []
                ),
            }
            if not list(match(t["interventions"])):
                continue
            data = (cache / "details" / (n + ".json")).read_bytes()
            a = json.loads(data)
            z = a["protocolSection"]
            zd = z["designModule"]
            if (
                a["hasResults"]
                or z["identificationModule"]["nctId"] != n
                or z["statusModule"]["lastUpdatePostDateStruct"]["date"] != t["updated"]
                or zd["studyType"] != "INTERVENTIONAL"
            ):
                raise ValueError(n)
            refs = z.get("referencesModule", {}).get("references", [])
            t.update(
                detail=digest(data),
                title=p["identificationModule"]["briefTitle"],
                registry_n=zd.get("enrollmentInfo", {}).get("count", ""),
                design=zd["designInfo"].get("interventionModel", ""),
                mask=zd["designInfo"].get("maskingInfo", {}).get("masking", ""),
                completed=s.get("completionDateStruct", {}).get("date", ""),
                references=sorted(
                    [
                        [x["type"], x.get("pmid", "")]
                        for x in refs
                        if x.get("type") in ("RESULT", "DERIVED")
                    ]
                ),
            )
    links = {}
    hits = {n for n, t in trials.items() if "detail" in t}
    refs = {m for n in hits for _, m in trials[n]["references"] if m}
    for f in sorted((cache / "pubmed").glob("[0-9]*.xml")):
        buf = f.read_bytes()
        el = ET.fromstring(buf)
        pm = el.findtext("MedlineCitation/PMID")
        if pm != f.stem:
            raise ValueError(pm)
        ns = {
            x.text
            for x in el.findall(
                "./MedlineCitation/Article/DataBankList/DataBank/AccessionNumberList/AccessionNumber"
            )
            if x.text in hits
        }
        if ns or pm in refs:
            links[pm] = {"accessions": sorted(ns), "digest": digest(buf)}
    if refs - set(links):
        raise ValueError("Missing publication")
    return {"release": STAMP, "project": d, "trials": trials, "articles": links}


def replay(check=False, cache=None):
    d, match = tools()
    if cache:
        obj = archive(cache)
        if check and packed(obj) != gzip.decompress(DATA.read_bytes()):
            raise ValueError("Archive changed")
        if not check:
            DATA.write_bytes(gzip.compress(packed(obj), mtime=0))
    obj = json.loads(gzip.decompress(DATA.read_bytes()))
    if obj["project"] != d or obj["release"] != STAMP:
        raise ValueError("Archive mismatch")
    prior = {m["key"]: m for m in read("../active_comparisons/medicines.csv")}
    remaining = {m["key"] for m in read("differences.csv")}
    links = defaultdict(set)
    for pm, a in obj["articles"].items():
        for n in a["accessions"]:
            links[n, pm].add("PubMed accession")
    rows = []
    directory = []
    for n, t in sorted(obj["trials"].items()):
        found = list(match(t["interventions"]))
        if bool(found) != ("detail" in t):
            raise ValueError(n)
        for kind, pm in t.get("references", []):
            if pm:
                links[n, pm].add(kind)
        directory.append(
            {
                "trial": n,
                "search": "|".join(t["queries"]),
                "status": t["status"],
                "updated": t["updated"],
                "matches": len(found),
                "sha256": t["digest"],
            }
        )
        for k, field, term in found:
            m = prior[k]
            rows.append(
                {
                    "trial": n,
                    "key": k,
                    "name": m["name"],
                    "planned": m["kept_plans"],
                    "unresolved_list_difference": k in remaining,
                    "lists": m["lists"],
                    "lab": m["lab"],
                    "field": field,
                    "term": term,
                    "registry_n": t["registry_n"],
                    "design": t["design"],
                    "mask": t["mask"],
                    "completed": t["completed"],
                    "status": t["status"],
                    "title": t["title"],
                    "detail_sha256": t["detail"],
                }
            )
    papers = [
        {
            "trial": n,
            "pmid": pm,
            "link": "|".join(sorted(v)),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pm}/",
            "article_sha256": obj["articles"][pm]["digest"],
        }
        for (n, pm), v in sorted(links.items())
    ]
    emit("directory.csv", directory, check)
    emit("matches.csv", rows, check)
    emit("links.csv", papers, check)
    print(
        d,
        len(directory),
        "trials",
        len({x["trial"] for x in rows}),
        "with matches",
        len({x["trial"] for x in papers}),
        "with a link",
        len(obj["articles"]),
        "papers",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    opts = p.parse_args()
    replay(opts.check, opts.cache)
