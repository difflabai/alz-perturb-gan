"""Match original DOI or PMID against the dated Retraction Watch dataset."""

import argparse
import csv
import hashlib
import re
from collections import Counter
from pathlib import Path

from registry import HERE, check, read_csv, save_csv, session

SNAPSHOT = "https://gitlab.com/crossref/retraction-watch-data/-/raw/067a3c4832d22af35b7700c5eea60499e6df102d/retraction_watch.csv"
SHA256 = "24701a3c4db51a9d4c60b482af56f90f5bb24da1f2b123a5f66371f8ccdf19ed"


def doi(s):
    return re.sub(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", "", s.strip().lower())


def compare(papers, reader):
    pm = {r["pmid"]: r["study"] for r in papers}
    ds = {doi(r["doi"]): r["study"] for r in papers if r["doi"]}
    check(
        len(pm) == len(ds) == len(papers) and "" not in pm and "" not in ds,
        "Missing or duplicate DOI or PMID",
    )
    counts = Counter()
    hits = []
    for row in reader:
        kind = row["RetractionNature"]
        counts[kind] += 1
        matched = set()
        for val, terms, normalizer in [
            ("OriginalPaperDOI", ds, doi),
            ("OriginalPaperPubMedID", pm, str.strip),
        ]:
            key = normalizer(row[val])
            if key in terms:
                matched.add(terms[key])
        for k in sorted(matched):
            hits.append((k, kind, row["Record ID"]))
    return counts, hits


def run(cache, folder, download):
    path = cache / "retraction_watch.csv"
    if download and not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        r = session().get(SNAPSHOT, timeout=160)
        r.raise_for_status()
        check(
            hashlib.sha256(r.content).hexdigest() == SHA256, "Unexpected source version"
        )
        path.write_bytes(r.content)
    check(hashlib.sha256(path.read_bytes()).hexdigest() == SHA256, "Archive mismatch")
    papers = read_csv(folder / "papers.csv")
    with path.open(encoding="utf-8-sig", newline="") as f:
        counts, hits = compare(papers, csv.DictReader(f))
    save_csv(
        folder / "notices.csv",
        [
            {
                "notice": kind,
                "records": counts[kind],
                "papers_screened": len(papers),
                "matches": sum(1 for _, typ, _ in hits if typ == kind),
                "match_ids": "|".join(k + "/" + i for k, typ, i in hits if typ == kind),
            }
            for kind in sorted(counts)
        ],
    )
    print(sum(counts.values()), "notices checked against", len(papers), "reports")
    check(not hits, "Review matched notices")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=HERE / "tables")
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    run(a.cache, a.tables, a.download)
