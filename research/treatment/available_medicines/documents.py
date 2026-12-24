"""Read public NLM documents for independent checks on extracted numbers. Keep cache outside Git."""

import argparse
import re
import time
from pathlib import Path
from xml.etree import ElementTree as ET

from extract import tsv
from registry import HERE, check, read_csv, session


def article_id(doc):
    ids = [
        v.text
        for v in doc.findall(".//article-meta/article-id")
        if v.get("pub-id-type") in ("pmc", "pmcid")
    ]
    check(
        ids and all(n.removeprefix("PMC") == ids[0].removeprefix("PMC") for n in ids),
        "Inconsistent or missing article ID",
    )
    return ids[0].removeprefix("PMC")


def fetch(cache, rows, *, extension=False, selected=None):
    s = session()
    cache.mkdir(parents=True, exist_ok=True)
    required = (
        {x["study"] for x in tsv("extension/numeric.tsv")}
        if extension
        else {x["trial"] for x in tsv("cells.tsv")}
    )
    if extension:
        required.add("calibrex")
        rows = [
            *rows,
            {"study": "qgst_corr", "pmc": "PMC9288847"},
            *(
                r
                for r in read_csv(HERE / "tables/papers.csv")
                if r["study"] == "calibrex"
            ),
        ]
    if selected is not None:
        required = set(selected)
    for ref in rows:
        if ref["study"] not in required:
            continue
        tag = ref["pmc"]
        if not tag:
            continue
        check(re.fullmatch(r"PMC\d+", tag), "Invalid repository ID")
        path = cache / f"{tag}.xml"
        if path.is_file():
            check(article_id(ET.parse(path).getroot()) == tag[3:], "Unexpected article")
            continue
        a = s.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pmc", "id": tag[3:], "retmode": "xml"},
            timeout=45,
        )
        a.raise_for_status()
        article = ET.fromstring(a.content).find("article")
        if article is not None and article.find("body") is not None:
            check(article_id(article) == tag[3:], "Unexpected article")
            path.write_bytes(ET.tostring(article, encoding="utf-8"))
            print(tag, ref["study"], "available", flush=True)
        else:
            print(tag, ref["study"], "unavailable", flush=True)
        time.sleep(0.45)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path)
    p.add_argument(
        "--extension", action="store_true", help="Supplementary trial checks"
    )
    args = p.parse_args()
    folder = (
        args.tables
        if args.tables is not None
        else HERE / ("extension" if args.extension else "tables")
    )
    fetch(args.cache, read_csv(folder / "papers.csv"), extension=args.extension)
