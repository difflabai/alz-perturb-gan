"""Audit notice links in public bibliographic indexes. Neither validates a trial's data."""

from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from extract import tsv
from registry import HERE, canonical, check, digest, save_csv, session


def medline(p):
    idx = p.findtext("./MedlineCitation/PMID")
    identifiers = {
        node.attrib["IdType"]: node.text
        for node in p.findall("./PubmedData/ArticleIdList/ArticleId")
    }
    check(identifiers["pubmed"] == idx, "Inconsistent PMID")
    entries = []
    for link in p.findall(
        "./MedlineCitation/CommentsCorrectionsList/CommentsCorrections"
    ):
        if link.attrib["RefType"] in (
            "CommentIn",
            "CommentOn",
            "RepublishedIn",
            "RepublishedFrom",
            "Cites",
        ):
            continue
        entries.append(
            link.attrib["RefType"] + ":" + (link.findtext("PMID") or "unspecified")
        )
    types = [
        n.text
        for n in p.findall(
            "./MedlineCitation/Article/PublicationTypeList/PublicationType"
        )
    ]
    flags = [
        k
        for k in types
        if any(
            q in k.lower()
            for q in ("retract", "erratum", "correction", "concern", "duplicate")
        )
    ]
    return {
        "pmid": idx,
        "doi": identifiers.get("doi", "").lower(),
        "pmc": identifiers.get("pmc", ""),
        "nlm_notices": "|".join(sorted(entries + flags)),
    }


def updates(doc, doi):
    check(doc["DOI"].lower() == doi, "Crossref DOI mismatch")
    out = []
    for v in ("update-to", "updated-by"):
        for x in doc.get(v, []):
            out.append(
                ":".join(
                    (v, x.get("type", "unspecified"), x.get("DOI", "unknown").lower())
                )
            )
    return "|".join(sorted(out))


def download(s, cache, ids):
    cache.mkdir(parents=True, exist_ok=True)
    missing = [k for k in ids if not (cache / (k + ".xml")).exists()]
    for i in range(0, len(missing), 20):
        group = missing[i : i + 20]
        reply = s.get(
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
            params={"db": "pubmed", "id": ",".join(group), "retmode": "xml"},
            timeout=55,
        )
        reply.raise_for_status()
        articles = ET.fromstring(reply.content).findall("PubmedArticle")
        check(
            sorted(medline(p)["pmid"] for p in articles) == sorted(group),
            "Missing or unexpected record",
        )
        for p in articles:
            (cache / (medline(p)["pmid"] + ".xml")).write_bytes(
                ET.tostring(p, encoding="utf-8")
            )
        time.sleep(0.5)


def run(cache, folder, fetch=False, *, extension=False):
    entries = tsv("extension/sources.tsv" if extension else "sources.tsv")
    ids = [r["pmid"] for r in entries]
    check(
        len(ids) == len(set(ids))
        and len(entries) == len({r["study"] for r in entries})
        and all(re.fullmatch("[0-9]+", i) for i in ids),
        "Non-unique or invalid source",
    )
    if fetch:
        s = session()
        download(s, cache, ids)
    summaries = []
    for spec in entries:
        idx = spec["pmid"]
        doc = ET.parse(cache / (idx + ".xml")).getroot()
        item = medline(doc)
        check(item["pmid"] == idx, "Unexpected PMID")
        abstract = [
            "".join(node.itertext())
            for node in doc.findall("./MedlineCitation/Article/Abstract/AbstractText")
        ]
        title = "".join(doc.find("./MedlineCitation/Article/ArticleTitle").itertext())
        doi = item["doi"]
        if doi:
            path = cache / (idx + ".json")
            if fetch and not path.exists():
                r = s.get(
                    "https://api.crossref.org/works/" + quote(doi, safe="/"), timeout=55
                )
                r.raise_for_status()
                data = r.json()["message"]
                updates(data, doi)
                path.write_bytes(canonical(data))
                time.sleep(0.27)
            item["crossref_notices"] = updates(json.loads(path.read_bytes()), doi)
        else:
            item["crossref_notices"] = "unavailable"
        item["text_sha256"] = digest([title, *abstract])
        summaries.append({"study": spec["study"], **item})
        if item["nlm_notices"] or item["crossref_notices"]:
            print(
                spec["study"], item["nlm_notices"], item["crossref_notices"], flush=True
            )
    save_csv(folder / "papers.csv", summaries)
    print(len(summaries), "references screened")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--tables", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--extension",
        action="store_true",
        help="Read extension/sources.tsv and use the extension output folder unless overridden",
    )
    args = parser.parse_args()
    folder = (
        args.tables
        if args.tables is not None
        else HERE / ("extension" if args.extension else "tables")
    )
    run(args.cache, folder, args.download, extension=args.extension)
