"""Retrieve just the public trial records and article material needed for the safety check."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import adverse
import documents
import extract
import registry as rg
from adverse import DEST
from registry import check, read_csv

STUDIES = {
    "resveratrol": "PMC4626244",
    "trans": "PMC8571425",
    "rgm": "PMC6240843",
    "dha": "PMC3259852",
}
S3 = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4626244.1/"
FIGURES = (
    "NEUROLOGY2015640441TT1.jpg",
    "NEUROLOGY2015640441TT2.jpg",
    "NEUROLOGY2015640441FF1.jpg",
    "supp_WNL.0000000000002035_Tables.pdf",
)
COMBO = "NCT00678431"


def fetch(cache):
    """Never overwrite a previously downloaded file."""
    exams = cache / "resv"
    trials = cache / "trials"
    for folder in (exams, trials):
        folder.mkdir(parents=True, exist_ok=True)
    s = rg.session()
    ids = {r["nct_id"] for r in adverse.groups().values()}
    for name in sorted(ids | {COMBO}):
        folder = exams if name == COMBO else trials
        if not (folder / (name + ".json")).exists():
            q = rg.get(s, "studies/" + name)
            check(rg.identity(q) == name, "Trial ID changed")
            rg.archive(folder, q)
            time.sleep(0.35)
    links = [r for r in read_csv(DEST.parent / "papers.csv") if r["study"] in STUDIES]
    documents.fetch(cache / "papers", links, selected=STUDIES)
    for name in FIGURES:
        f = exams / name
        if not f.exists():
            reply = s.get(S3 + name, timeout=(15, 60))
            reply.raise_for_status()
            with f.open("xb") as out:
                out.write(reply.content)
    verify(cache)
    adverse.extract_all(trials)


def norm(el):
    return " ".join("".join(el.itertext()).split())


def article(cache, pmc):
    doc = ET.parse(cache / "papers" / (pmc + ".xml")).getroot()
    check(documents.article_id(doc) == pmc[3:], "Article ID")
    body = doc.find("body")
    for content in doc.findall("floats-group"):
        body.append(content)
    return body


def fingerprints(cache):
    # Pin binary assets byte for byte. Ignore XML layout and changes to citation metadata.
    for name in FIGURES:
        yield {
            "name": name,
            "content": "file",
            "sha256": hashlib.sha256((cache / "resv" / name).read_bytes()).hexdigest(),
        }
    for tag in STUDIES.values():
        body = norm(article(cache, tag)).encode()
        yield {
            "name": tag,
            "content": "body_text",
            "sha256": hashlib.sha256(body).hexdigest(),
        }
    protocol = rg.load(cache / "resv", COMBO)["protocolSection"]
    yield {"name": COMBO, "content": "protocol", "sha256": rg.digest(protocol)}


def table(doc, tag):
    t = doc.find(f".//table-wrap[@id='{tag}']")
    return [[norm(x) for x in row] for row in t.findall(".//tr")]


def verify(cache):
    check(
        list(fingerprints(cache)) == read_csv(DEST / "sources.csv"),
        "Use the dated articles, images and registry record",
    )
    body = {study: article(cache, pmc) for study, pmc in STUDIES.items()}
    dha = table(body["dha"], "T2")
    check(
        any("DHA Group (n = 238)" in r and "Placebo Group (n = 164)" in r for r in dha),
        "DHA arm totals",
    )
    for event, x, y in [
        ("Any adverse event", 214, 144),
        ("Death", 11, 4),
        ("Deep venous thrombosis or pulmonary embolus", 8, 2),
    ]:
        row = next(r for r in dha if r[0] == event)
        check(tuple(int(i.split()[0]) for i in row[1:3]) == (x, y), "DHA event count")
    visits = {(r["trial"], r["arm"]): r for r in extract.tsv(DEST / "visits.tsv")}
    # The US tables and flowchart are images. Their counts were read by hand.
    # The machine-readable body and the trial results provide some duplicate observations.
    us = norm(body["resveratrol"])
    tr = norm(body["trans"])
    for key, doc in (("us", us), ("trans", tr)):
        for k in ("treated", "control"):
            r = visits[key, k]
            for point in ("start", "end"):
                check(f"{r[point]} ± {r[point + '_sd']}" in doc, "Clinical mean or SD")
    for phrase in (
        "(355 on drug, 302 on placebo)",
        "113 out of 119",
        "3 deaths (1 on drug, 2 on placebo)",
        "104 completed",
        "0.92 ± 4.9",
        "0.54 ± 3.2",
    ):
        check(phrase in us, "US report changed")
    study = rg.load(cache / "trials", "NCT01504854")["resultsSection"]
    (events,) = [
        r
        for r in study["outcomeMeasuresModule"]["outcomeMeasures"]
        if r["title"] == "Number of Adverse Events"
    ]
    check(
        [r["title"] for r in events["groups"]] == ["Resveratrol", "Placebo"],
        "Outcome order",
    )
    stats = extract.by_id(
        events["classes"][0]["categories"][0]["measurements"], events["groups"]
    )
    denom = extract.by_id(events["denoms"][0]["counts"], events["groups"])
    check(
        [x["value"] for x in stats] == ["355", "302"]
        and [x["value"] for x in denom] == ["56", "48"],
        "Event patient counts",
    )
    tb = table(body["trans"], "Tab2")
    for j, expected in [(3, (6, 5)), (6, (6, 3))]:
        check(tuple(int(x.split()[0]) for x in tb[j][1:3]) == expected, "System counts")
    check(
        "diarrhea (6 patients on trans-resveratrol and 5 on placebo)" in tr,
        "Symptom counts",
    )
    rgm = body["rgm"]
    for phrase in (
        "NCT00678431",
        "17 treatment and 15 control",
        "−0.75 ± 9.00",
        "−5.58 ± 11.37",
        "29 AEs from 4 control subjects and 7 AEs from 3 treatment subjects",
    ):
        check(phrase in norm(rgm), "Combination text")
    data = table(rgm, "tbl4")
    check(
        "Control" in data[0][1] and "Treatment" in data[0][2], "Combination arm order"
    )
    check(
        [x[1:3] for x in data[1:]]
        == [[x["control"], x["treated"]] for x in extract.tsv(DEST / "rgm_events.tsv")],
        "Combination event table",
    )
    means = table(rgm, "tbl2")
    for i, key in [(7, "start"), (10, "end")]:
        target = [
            visits["rgm", k][col]
            for k in ("control", "treated")
            for col in (key, key + "_sd")
        ]
        check(means[i][2:] == target, "Combination visit table")
    protocol = rg.load(cache / "resv", COMBO)["protocolSection"]
    check(
        protocol["designModule"]["enrollmentInfo"] == {"count": 27, "type": "ACTUAL"},
        "Enrollment",
    )
    print(
        "Four article bodies, three images, supplement and separate combination record checked"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    fetch(args.cache)
