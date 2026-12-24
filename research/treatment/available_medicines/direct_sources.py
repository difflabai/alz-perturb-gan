"""Revisit direct galantamine and donepezil comparisons, allowing studies without posted results."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
from xml.etree import ElementTree as ET

import documents
import extract
import notices
import papers
import registry as rg
from registry import HERE, check, digest, read_csv, save_csv

FOLDER = HERE / "extension" / "direct"
QUERY = "(galantamine[tiab] OR galanthamine[tiab] OR reminyl[tiab] OR razadyne[tiab] OR galantamine[mh]) AND (donepezil[tiab] OR aricept[tiab] OR E2020[tiab] OR donepezil[nm]) AND (randomized controlled trial[pt] OR controlled clinical trial[pt] OR random*[tiab] OR trial[tiab] OR head-to-head[tiab])"
EARLY = "https://api.openalex.org/works/W3030056500"
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
KINDS = {
    "Randomized Controlled Trial",
    "Controlled Clinical Trial",
    "Clinical Trial",
    "Pragmatic Clinical Trial",
    "Clinical Trial, Phase IV",
}
FOCUS = {
    "function",
    "short",
    "combination",
    "adherence",
    "other_outcome",
    "uncertain",
    "secondary",
    "protocol",
    "comment",
}
ARTICLES = {
    "japan": "PMC4439833",
    "china": "PMC3518285",
    "iran": "PMC4386115",
    "us": "PMC6604617",
    "csf": "PMC4046577",
}
LINKS = {
    "nihr2006.pdf": "https://njl-admin.nihr.ac.uk/document/download/2001243",
    "iqwig.pdf": "https://www.iqwig.de/download/a05-19a_final_report_cholinesterase_inhibitors_in_alzheimers_disease.pdf",
    "iqde.pdf": "https://www.iqwig.de/download/a05-19a_abschlussbericht_cholinesterasehemmer_bei_alzheimer_demenz.pdf",
    "ohsu.pdf": "https://www.ohsu.edu/sites/default/files/2019-01/Alzheimers_final_report_original_APR_05.pdf",
    "haspdf.pdf": "https://www.has-sante.fr/upload/docs/application/pdf/annexe_1.pdf",
    "shao.pdf": "https://e-century.us/files/ijcem/8/2/ijcem0004028.pdf",
    "dee-0005-0135-g01.jpg": "https://pmc-oa-opendata.s3.amazonaws.com/PMC4439833.1/dee-0005-0135-g01.jpg",
    "ndt-8-571f1.jpg": "https://pmc-oa-opendata.s3.amazonaws.com/PMC3518285.1/ndt-8-571f1.jpg",
    "dee-0005-0096-g01.jpg": "https://pmc-oa-opendata.s3.amazonaws.com/PMC4386115.1/dee-0005-0096-g01.jpg",
}


def text(el):
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def search(session):
    reply = session.get(
        BASE + "esearch.fcgi",
        params={"db": "pubmed", "term": QUERY, "retmode": "json", "retmax": 1000},
        timeout=60,
    )
    reply.raise_for_status()
    hits = reply.json()["esearchresult"]
    check(
        not hits.get("errorlist") and not hits.get("warninglist"), "Check query parsing"
    )
    ids = hits["idlist"]
    check(len(ids) == len(set(ids)) == int(hits["count"]), "Incomplete live query")
    return ids


def get_ids():
    rows = read_csv(FOLDER / "screen.csv")
    ids = [r["pmid"] for r in rows]
    check(
        len(ids) == len(set(ids)) == 221
        and all(re.fullmatch("[0-9]+", v) for v in ids),
        "PubMed set",
    )
    return ids


def download(cache, ids):
    """Request the dated public IDs, preserving separately indexed book chapters."""
    s = rg.session()
    cache.mkdir(parents=True, exist_ok=True)
    missing = [i for i in ids if not (cache / (i + ".xml")).exists()]
    for j in range(0, len(missing), 20):
        batch = missing[j : j + 20]
        res = s.get(
            BASE + "efetch.fcgi",
            params={"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
            timeout=60,
        )
        res.raise_for_status()
        entries = list(ET.fromstring(res.content))
        check(
            sorted([r.findtext(".//PMID") for r in entries]) == sorted(batch),
            "Unexpected NLM result",
        )
        for q in entries:
            check(q.tag in {"PubmedArticle", "PubmedBookArticle"}, "Record type")
            (cache / (q.findtext(".//PMID") + ".xml")).write_bytes(
                ET.tostring(q, encoding="utf-8")
            )
        time.sleep(0.45)
    previous = cache / "W3030056500.json"
    if not previous.exists():
        res = s.get(EARLY, timeout=50)
        res.raise_for_status()
        previous.write_bytes(rg.canonical(res.json()))
    for code in registrations():
        if not (cache / (code + ".json")).exists():
            item = rg.get(s, "studies/" + code)
            check(rg.identity(item) == code, "Wrong record")
            rg.archive(cache, item)
            time.sleep(0.4)
    documents.fetch(
        cache,
        [{"study": name, "pmc": pmc} for name, pmc in ARTICLES.items()],
        selected=ARTICLES,
    )
    for name, url in LINKS.items():
        if (cache / name).exists():
            continue
        res = s.get(url, timeout=(20, 80))
        res.raise_for_status()
        check(
            res.content.startswith(b"%PDF" if name.endswith(".pdf") else b"\xff\xd8"),
            "Expected a public table or figure",
        )
        (cache / name).write_bytes(res.content)
    for k in extract.tsv(FOLDER / "selection.tsv"):
        if k["role"] not in FOCUS:
            continue
        item = papers.medline(ET.parse(cache / (k["pmid"] + ".xml")).getroot())
        doi = item["doi"]
        f = cache / ("doi-" + item["pmid"] + ".json")
        if doi and not f.exists():
            res = s.get(
                "https://api.crossref.org/works/" + quote(doi, safe="/"), timeout=45
            )
            res.raise_for_status()
            record = res.json()["message"]
            papers.updates(record, doi)
            f.write_bytes(rg.canonical(record))
            time.sleep(0.33)


def registrations():
    regs = extract.tsv(FOLDER / "register.tsv")
    assigned = {r["nct_id"]: r for r in regs}
    expected = {
        r["nct_id"]
        for r in read_csv(FOLDER.parent / "protocols.csv")
        if {"donepezil", "galantamine"} <= set(r["names"].split("|"))
    }
    check(
        expected == assigned.keys() and len(regs) == len(expected) == 7,
        "Trial selection",
    )
    return assigned


def trials(cache):
    index = {r["nct_id"]: r for r in read_csv(FOLDER.parent / "protocols.csv")}
    for k, meta in registrations().items():
        q = rg.load(cache, k)
        info = rg.summary(q)
        p = q["protocolSection"]
        design = p["designModule"]
        n = design["enrollmentInfo"]
        snap = index[k]
        check(
            info["allocation"] == "RANDOMIZED"
            and n["type"] == snap["enrollment_type"]
            and str(n["count"]) == snap["enrollment"]
            and int(info["has_results"]) == int(snap["results"])
            and p["statusModule"]["overallStatus"] == snap["status"],
            "Snapshot changed",
        )
        yield {
            "trial": meta["trial"],
            **info,
            "enrollment": n["count"],
            "enrollment_type": n["type"],
            "status": snap["status"],
            "design": design["designInfo"]["interventionModel"],
        }


def summary(cache, ids):
    selection = extract.tsv(FOLDER / "selection.tsv")
    follow = {x["pmid"]: x for x in selection}
    check(
        len(selection) == len(follow) and follow.keys() <= set(ids), "Manual selections"
    )
    for pmid in ids:
        doc = ET.parse(cache / (pmid + ".xml")).getroot()
        check(doc.findtext(".//PMID") == pmid, "PMID mismatch")
        types = {t.text for t in doc.findall(".//PublicationType")}
        article = doc.tag == "PubmedArticle"
        if article:
            meta = papers.medline(doc)
        else:
            check(doc.tag == "PubmedBookArticle", "Unrecognized article")
            meta = {
                "pmid": pmid,
                "doi": "",
                "pmc": "",
                "nlm_notices": "book_not_screened",
            }
        tagged = bool(types & KINDS)
        check(not tagged or pmid in follow, "Review trial label")
        selected = follow.get(pmid, {})
        role = selected.get(
            "role",
            "synthesis"
            if types & {"Review", "Systematic Review", "Meta-Analysis"}
            else "no_direct_trial_identified",
        )
        if role in FOCUS and meta["doi"]:
            source = json.loads((cache / ("doi-" + pmid + ".json")).read_bytes())
            updates = papers.updates(source, meta["doi"])
        elif role in FOCUS:
            updates = "no_doi"
        else:
            updates = "not_screened"
        title = text(doc.find(".//ArticleTitle" if article else ".//BookTitle"))
        abstract = text(doc.find(".//Abstract"))
        check(title, "Missing title")
        yield {
            **meta,
            "article": int(article),
            "tagged": int(tagged),
            "abstract": int(bool(abstract)),
            "trial": selected.get("trial", ""),
            "role": role,
            "crossref_notices": updates,
            "text_sha256": digest([title, abstract]),
        }


def retraction_matches(cache, rows):
    path = cache / "retraction_watch.csv"
    check(sha256(path.read_bytes()).hexdigest() == notices.SHA256, "Notice source")
    byid = {r["pmid"] for r in rows}
    bydoi = {notices.doi(r["doi"]): r["pmid"] for r in rows if r["doi"]}
    counts = Counter()
    hits = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            kind = r["RetractionNature"]
            counts[kind] += 1
            for k in {
                r["OriginalPaperPubMedID"].strip(),
                bydoi.get(notices.doi(r["OriginalPaperDOI"])),
            } & byid:
                hits.append((kind, k, r["Record ID"]))
    for kind, number in sorted(counts.items()):
        matches = [(key, idx) for t, key, idx in hits if kind == t]
        yield {
            "kind": kind,
            "records": number,
            "pmids": len(byid),
            "dois": len(bydoi),
            "matches": len(matches),
            "ids": "|".join(key + "/" + idx for key, idx in matches),
        }


def earlier_report(cache):
    """An indexed abstract matching the later GAL-CH-100 report. Pin content instead of changing citation counts."""
    meta = json.loads((cache / "W3030056500.json").read_bytes())
    words = sorted(
        (i, w) for w, loc in meta["abstract_inverted_index"].items() for i in loc
    )
    abstract = " ".join(w for _, w in words)
    check(
        meta["doi"] == "https://doi.org/10.3760/j.issn:1006-7876.2006.06.005"
        and meta["publication_year"] == 2006,
        "Earlier China record",
    )
    check(
        all(
            key in abstract
            for key in [
                "233 patients",
                "16-week",
                "110 patients in galantamine",
                "108 patients in donepezil",
                "P=0.098",
                "P=0.447",
                "P=0.012",
            ]
        ),
        "Check earlier abstract manually",
    )
    return {
        "id": "china_2006",
        "content": "indexed_abstract",
        "url": EARLY,
        "sha256": digest([meta["doi"], abstract]),
    }


def documents_summary(cache):
    yield earlier_report(cache)
    for k, pmc in ARTICLES.items():
        article = ET.parse(cache / (pmc + ".xml")).getroot()
        check(documents.article_id(article) == pmc[3:], "Article mismatch")
        yield {
            "id": k,
            "content": "article",
            "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/",
            "sha256": digest(
                [text(article.find(v)) for v in ("body", "back", "floats-group")]
            ),
        }
    for name, url in LINKS.items():
        yield {
            "id": name,
            "content": "file",
            "url": url,
            "sha256": sha256((cache / name).read_bytes()).hexdigest(),
        }


def run(where, folder, ids, fetch=False):
    here = where / "direct"
    if fetch:
        download(here, ids)
        rw = where / "papers" / "retraction_watch.csv"
        if not rw.exists():
            rw.parent.mkdir(exist_ok=True, parents=True)
            r = rg.session().get(notices.SNAPSHOT, timeout=150)
            r.raise_for_status()
            check(sha256(r.content).hexdigest() == notices.SHA256, "Archive changed")
            rw.write_bytes(r.content)
    rows = list(summary(here, ids))
    save_csv(folder / "screen.csv", rows)
    save_csv(folder / "registrations.csv", list(trials(here)))
    save_csv(folder / "notices.csv", list(retraction_matches(where / "papers", rows)))
    save_csv(folder / "sources.csv", list(documents_summary(here)))
    print(
        len(rows),
        "PubMed records,",
        sum(r["tagged"] for r in rows),
        "trial tags,",
        len(registrations()),
        "registry matches",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Root of the cache")
    parser.add_argument(
        "--tables", type=Path, required=True, help="Fresh directory outside the review"
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--compare-live", action="store_true")
    args = parser.parse_args()
    ids = get_ids()
    check(
        not args.tables.resolve().is_relative_to(HERE),
        "Keep downloads and fresh extracts outside this review",
    )
    check(not args.cache.resolve().is_relative_to(HERE), "Cache outside the review")
    if args.compare_live:
        live = search(rg.session())
        print(
            "Difference from snapshot",
            len(set(live) - set(ids)),
            "added",
            len(set(ids) - set(live)),
            "absent",
        )
    run(args.cache, args.tables, ids, args.download)
