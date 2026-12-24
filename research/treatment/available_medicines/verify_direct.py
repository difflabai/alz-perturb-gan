"""Replay direct comparisons and optionally check source cells against a separate local cache."""

from __future__ import annotations

import argparse
import re
import tempfile
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import appraise
import direct_evidence as calc
import direct_sources as sources
import extract
import verify
import verify_extension
from direct_sources import FOLDER, text
from registry import HERE, check, read_csv, save_csv


def manifest():
    return "".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(FOLDER.iterdir())
        if p.suffix in {".tsv", ".csv"}
    )


def rows(name):
    return read_csv(FOLDER / (name + ".csv"))


def source_checks(cache):
    """Check machine-readable cells. Scans, graphs and remaining review cells need visual review."""
    articles = {
        k: ET.parse(cache / (pmc + ".xml")).getroot()
        for k, pmc in sources.ARTICLES.items()
    }

    def table(study, t):
        block = articles[study].find('.//table-wrap[@id="' + t + '"]')
        check(block is not None, study + " table " + t)
        return [[text(c) for c in tr] for tr in block.findall(".//tr")]

    events = {
        (r["trial"], r["endpoint"]): appraise.arms(r)
        for r in extract.tsv(FOLDER / "events.tsv")
    }

    def compare(study, t, a, b, indices):
        cells = table(study, t)
        for key, idx in indices.items():
            g, n, d, m = events[study, key]
            row = cells[idx]
            count_g, count_d = [int(row[i].split()[0]) for i in [a, b]]
            if key == "incomplete":
                count_g = n - count_g
                count_d = m - count_d
            check((g, d) == (count_g, count_d), f"{study} {key} count")
            header = table("iran", "T1")[1] if study == "iran" else cells[0]
            for col, expected in [(a, n), (b, m)]:
                check(
                    str(expected) in re.findall("[0-9]+", header[col]),
                    f"{study} {key} denominator",
                )

    compare("japan", "T1", 3, 1, {"nausea": 1, "vomiting": 2})
    compare("iran", "T3", 4, 1, {"incomplete": 1, "stopped_ae": 3, "deaths": 5})
    compare(
        "iran",
        "T5",
        4,
        1,
        {"nausea": 1, "vomiting": 2, "diarrhea": 3, "weight_loss": 5},
    )
    compare(
        "china",
        "t3-ndt-8-571",
        1,
        2,
        {"any": 1, "nausea": 2, "vomiting": 3, "diarrhea": 6, "slow_heart": 7},
    )
    compare(
        "csf",
        "T2",
        3,
        2,
        {"nausea": 1, "vomiting": 2, "diarrhea": 5, "weight_loss": 10},
    )
    for study in ("csf", "china"):
        g, _, d, _ = events[study, "deaths"]
        check(
            g == d == 0
            and "No deaths were reported" in text(articles[study].find("body")),
            study + " mortality",
        )
    scores = calc.index()
    jap = table("japan", "T3")
    demo = table("japan", "T2")
    check(
        demo[2][1:] == ["9/10", "8/11", "8/9"]
        and re.findall(r"\d+", " ".join(demo[0])) == ["19", "17", "19"],
        "Check conflicting Japan totals",
    )
    for metric, first in [("FAQ", 17), ("MMSE", 1), ("ADAS-cog", 5)]:
        check(jap[first][0] == metric, "Japan row")
        for j, visit in enumerate(("entry", "6 months", "12 months"), 1):
            if j == 2 and metric != "FAQ":
                continue
            row = scores["japan", metric, visit]
            for side, i in (("g", first + 3), ("d", first + 1)):
                check(
                    jap[i][j].rstrip("†*") == row[side] + "±" + row[side + "_spread"],
                    "Japanese means and SDs",
                )
    for metric, t in [("MMSE", "T6"), ("ADAS-cog", "T7")]:
        cells = table("iran", t)
        for j, visit in ((1, "entry"), (5, "16 months")):
            row = scores["iran", metric, visit]
            for side, i in (("g", 4), ("d", 1)):
                check(
                    cells[i][j] == row[side] + " (" + row[side + "_spread"] + ")",
                    "Iranian means and SDs",
                )
    china = text(articles["china"].find("body"))
    c = scores["china", "ADCS-ADL", "16 weeks"]
    check(
        f"{c['g']} ± {c['g_spread']} versus {c['d']} ± {c['d_spread']}" in china
        and "30% versus 48%" in china,
        "China outcome or GI rates",
    )
    check(
        table("china", "t3-ndt-8-571")[1][1:] == ["51 (44)", "54 (47)"],
        "China any event",
    )
    us = table("us", "T2")
    causes = {
        r["endpoint"]: r
        for r in read_csv(HERE / "tables/supplement.csv")
        if r["study"] == "gal_stop"
    }
    causes["total"] = appraise.index(read_csv(HERE / "tables/records.csv"))[
        "gal_stop", "nonadherent"
    ]
    for key, idx in [
        ("total", 2),
        ("no_assessment", 4),
        ("cost", 5),
        ("drug_ae", 6),
        ("other", 7),
        ("unknown", 8),
    ]:
        g, n, d, m = appraise.arms(causes[key])
        check(
            us[idx][2].split()[0] == str(g)
            and us[idx][1].split()[0] == str(d)
            and (n, m) == (66, 67),
            "US adherence",
        )
    for pmid, phrases in [
        (12875613, ["n = 94", "n = 88", "-0.52 +/- 0.39", "-1.58 +/- 0.42"]),
        (14716700, ["46% galantamine", "25% donepezil"]),
    ]:
        abstract = text(ET.parse(cache / f"{pmid}.xml").find(".//Abstract"))
        check(all(s in abstract for s in phrases), "UK or European abstract")


def scope():
    screen = rows("screen")
    ids = sources.get_ids()
    check(
        len(ids) == 221
        and sum(int(r["tagged"]) for r in screen) == 34
        and sum(int(r["abstract"]) for r in screen) == 219,
        "Screening counts",
    )
    detail = extract.tsv(FOLDER / "selection.tsv")
    byid = {r["pmid"]: r["role"] for r in detail}
    check(len(byid) == len(detail) == 39 and byid.keys() <= set(ids), "Reasons")
    focus = [r for r in screen if r["role"] in sources.FOCUS]
    check(
        len(focus) == 16
        and sum(bool(r["doi"]) for r in focus) == 15
        and not any(
            r["nlm_notices"] or r["crossref_notices"] not in ("", "no_doi")
            for r in focus
        ),
        "Check notices",
    )
    for r in screen:
        check(r["pmid"] in byid or r["tagged"] == "0", "Missing trial disposition")
        if r["pmid"] in byid:
            check(r["role"] == byid[r["pmid"]], "Review role")
    regs = rows("registrations")
    check(
        len(regs) == 7
        and set(sources.registrations()) == {r["nct_id"] for r in regs}
        and [r["trial"] for r in regs if r["has_results"] == "True"] == ["us"],
        "Registry matches",
    )
    notices = rows("notices")
    check(
        sum(int(r["records"]) for r in notices) == 74926
        and all(
            r["matches"] == "0" and r["pmids"] == "221" and r["dois"] == "200"
            for r in notices
        ),
        "Retraction Watch",
    )
    check(len(rows("sources")) == 15, "Source hashes")
    check(
        [
            (r["endpoint"], r["arm"], r["status"])
            for r in rows("rounding")
            if r["status"] not in ("consistent", "no_total_check")
        ]
        == [("gi", "d", "exceeds_any_event"), ("any", "d", "total_does_not_round")],
        "Recheck China percentages",
    )
    check(
        len(rows("paired")) == 16
        and sum(int(r["consistent_with_g_p"]) for r in rows("paired")) == 8,
        "Repeated measurements",
    )
    check(
        len(rows("risks")) == 40
        and len(rows("uk_rates")) == 9
        and len(rows("cost")) == 10
        and len(rows("uk_sensitivity")) == 4,
        "Coverage",
    )
    calc.check_presentation_totals(rows("presentations"))


def replay(cache=None, source=None):
    for directory, expected in [
        (HERE, verify.manifest()),
        (FOLDER.parent, verify_extension.manifest()),
        (FOLDER, manifest()),
    ]:
        check(
            (directory / "SHA256SUMS").read_text() == expected,
            "Unexpected input change in " + directory.name,
        )
    scope()
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        calc.run(scratch)
        skipped = {
            "screen.csv",
            "notices.csv",
            "sources.csv",
            "registrations.csv",
            "presentations.csv",
        }
        if cache:
            sources.run(cache, scratch, sources.get_ids())
            source_checks(cache / "direct")
            skipped = {"presentations.csv"}
        if source:
            save_csv(scratch / "presentations.csv", calc.presentations(source))
            skipped.remove("presentations.csv")
        expected = {p.name for p in FOLDER.glob("*.csv")} - skipped
        check({p.name for p in scratch.iterdir()} == expected, "Replay incomplete")
        for name in sorted(expected):
            check(
                (scratch / name).read_bytes() == (FOLDER / name).read_bytes(),
                "Replay differs in " + name,
            )
        print(
            len(expected),
            "recomputed files matched. Source manifests and totals verified.",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, help="Root containing direct and papers subfolders"
    )
    p.add_argument("--source", type=Path, help="Directory containing the dated pca.csv")
    args = p.parse_args()
    replay(args.cache, args.source)
