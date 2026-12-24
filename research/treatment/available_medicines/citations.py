"""Trace public registry-to-PubMed links. A citation or indexing term is not an outcome."""

import argparse
import re
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import notices
import papers
from expanded import FOLDER
from registry import check, digest, read_csv, save_csv, session


def catalog(timing):
    pairs = []
    for r in timing:
        if r["results"] != "0":
            continue
        for kind in ["results", "derived"]:
            for code in r["pmids_" + kind].split("|"):
                if code:
                    check(re.fullmatch("[0-9]+", code), "Unexpected reference")
                    pairs.append((r["nct_id"], code, kind))
    check(len(set(pairs)) == len(pairs), "Repeat reference")
    return sorted(pairs)


def describe(cache, code):
    tree = ET.parse(cache / f"{code}.xml").getroot()
    identity = papers.medline(tree)
    check(code == identity["pmid"], "Reference mismatch")
    article = tree.find("./MedlineCitation/Article")

    def words(e):
        return " ".join(" ".join(e.itertext()).split())

    title = words(article.find("ArticleTitle"))
    abstract = " ".join(words(e) for e in article.findall("./Abstract/AbstractText"))
    labels = [n.text for n in article.findall("./PublicationTypeList/PublicationType")]
    found = set(re.findall(r"\bNCT\d{8}\b", title + " " + abstract))
    return {
        **identity,
        "has_abstract": int(bool(abstract)),
        "indexed_rct": int("Randomized Controlled Trial" in labels),
        "text_sha256": digest([title, abstract]),
    }, found


def run(cache, folder, download=False):
    pairs = catalog(read_csv(folder / "timing.csv"))
    ids = sorted({code for _, code, _ in pairs})
    if download:
        papers.download(session(), cache, ids)
    indexed = {code: describe(cache, code) for code in ids}
    rows = [
        {
            "nct_id": trial,
            "reference_type": kind,
            **indexed[code][0],
            "id_in_title_or_abstract": int(trial in indexed[code][1]),
        }
        for trial, code, kind in pairs
    ]
    save_csv(folder / "citations.csv", rows)
    with tempfile.TemporaryDirectory() as tmp:
        private = Path(tmp)
        save_csv(
            private / "papers.csv",
            [{"study": key, **row} for key, (row, _) in indexed.items()],
        )
        notices.run(cache, private, download)
        (folder / "citation_notices.csv").write_bytes(
            (private / "notices.csv").read_bytes()
        )
    print(
        len({r["nct_id"] for r in rows}),
        "linked registrations,",
        len(pairs),
        "links,",
        len(ids),
        "distinct reports,",
        len({r["nct_id"] for r in rows if r["id_in_title_or_abstract"]}),
        "registrations with text matches",
    )
    print(
        "References per registration",
        Counter(Counter(r["nct_id"] for r in rows).values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--tables", type=Path, default=FOLDER)
    p.add_argument("--download", action="store_true")
    a = p.parse_args()
    run(a.cache, a.tables, a.download)
