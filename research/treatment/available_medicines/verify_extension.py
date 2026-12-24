"""Check the extended review offline, optionally re-reading the frozen source files."""

from __future__ import annotations

import argparse
import contextlib
import math
import shutil
import tempfile
from collections import Counter
from hashlib import sha256
from io import StringIO
from pathlib import Path

import appraise
import archive_check
import availability
import citations
import consistency
import coverage_check
import diagnoses
import expanded
import labels
import linkage
import market
import notices
import papers
import products
import sensitivity
import trails
import verify
from expanded import FOLDER
from extract import tsv
from registry import HERE, check, read_csv, save_csv
from verify import NCT, SHA, check_risk, unique


def manifest():
    paths = sorted(
        p for p in FOLDER.iterdir() if p.suffix in {".csv", ".tsv", ".sha256"}
    )
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths)


def data(name):
    return read_csv(FOLDER / (name + ".csv"))


def timing_check():
    protocols = data("protocols")
    coverage_check.check_overlap(protocols)
    check(
        len(protocols) == 7802 and all(NCT.fullmatch(r["nct_id"]) for r in protocols),
        "Protocol scope",
    )
    selected = linkage.subset(FOLDER)
    timing = unique(data("timing"), "nct_id")
    check(timing.keys() == selected.keys() and len(timing) == 496, "Timing scope")
    for code, row in timing.items():
        check(
            all(
                row[k] == selected[code][k]
                for k in (
                    "queries",
                    "results",
                    "names",
                    "additional_names",
                    "primary_completion",
                )
            ),
            "Protocol disagreement",
        )
        for moment, col in (("start", "start"), ("completion", "primary_completion")):
            check(
                row["relative_to_" + moment]
                == linkage.timing(row["first_submission"], row[col]),
                "Check dates",
            )
    for status, size, linked, start, early, late in [
        ("0", 234, 114, (81, 23, 130), (34, 65), (13, 169)),
        ("1", 262, 180, (150, 38, 74), (3, 10), (8, 252)),
    ]:
        subset = [r for r in timing.values() if r["results"] == status]
        check(
            len(subset) == size
            and sum(bool(r["pmids_results"] or r["pmids_derived"]) for r in subset)
            == linked,
            "Result links",
        )
        check(
            Counter(r["relative_to_start"] for r in subset)
            == dict(zip(["by", "same_month", "after"], start, strict=True)),
            "First submission",
        )
        for era, expected in [(False, early), (True, late)]:
            window = [
                r for r in subset if (r["primary_completion"][:4] >= "2008") == era
            ]
            check(
                (
                    sum(r["relative_to_completion"] == "after" for r in window),
                    len(window),
                )
                == expected,
                "Completion era",
            )
    refs = data("citations")
    check(
        citations.catalog(timing.values())
        == [(r["nct_id"], r["pmid"], r["reference_type"]) for r in refs],
        "Missing or misattributed reference",
    )
    matched = [r for r in refs if r["id_in_title_or_abstract"] == "1"]
    check(
        len({r["nct_id"] for r in matched}) == 88
        and len({r["nct_id"] for r in matched if r["indexed_rct"] == "1"}) == 70,
        "Explicit identifiers",
    )
    per_article = {}
    for r in refs:
        core = {
            k: v
            for k, v in r.items()
            if k not in {"nct_id", "reference_type", "id_in_title_or_abstract"}
        }
        check(
            per_article.setdefault(r["pmid"], core) == core
            and SHA.fullmatch(r["text_sha256"]),
            "Unequal copies of one reference",
        )
    check(
        len(refs) == 193
        and len(per_article) == 176
        and sum(int(r["has_abstract"]) for r in per_article.values()) == 174
        and sum(int(r["indexed_rct"]) for r in per_article.values()) == 125,
        "Linked report count",
    )
    print(
        f"{len(protocols)} protocols, {len(selected)} title matches in window, {len(refs)} links for registrations without results"
    )


def risk_row(r):
    check(min(int(r[c]) for c in ("n_treated", "n_control")) > 0, "Empty denominator")
    if r["measure"] == "people":
        check_risk(r)
        check(not r["arm_subtraction"], "People mixed with means")
        return
    check(
        all(not r[c] for c in ("difference_pp", "low_pp", "high_pp")),
        "Risk interval without a person count",
    )
    gap = float(r["treated"]) - float(r["control"])
    check(
        math.isfinite(gap)
        and math.isclose(gap, float(r["arm_subtraction"]), abs_tol=1e-12, rel_tol=0),
        "Subtraction",
    )


def extractions():
    groups = unique(tsv("extension/groups.tsv"), "id")
    specs = appraise.index(tsv("extension/outcomes.tsv"))
    selected = {r["nct_id"] for r in groups.values()}
    review = unique(data("review"), "nct_id")
    check(
        len(review) == 275
        and len(groups) == 29
        and len(selected) == 25
        and selected
        == {k for k, r in review.items() if r["review"] == "Further extraction"},
        "Comparison scope",
    )
    check(
        Counter(r["category"] for r in data("map"))
        == {
            "F": 5,
            "M": 24,
            "N": 12,
            "C": 8,
            "B": 72,
            "I": 51,
            "S": 15,
            "P": 12,
            "X": 76,
        },
        "Review categories",
    )
    check(
        len(tsv("extension/excluded.tsv")) == 14
        and all(
            r["review"].strip() and r["comparison"].strip() for r in review.values()
        ),
        "Disposition",
    )
    records = appraise.index(data("records"))
    check(
        len(records) == 144 and {k[0] for k in records} == groups.keys(),
        "Missing group",
    )
    check(
        {k for k, r in records.items() if r["role"]} == specs.keys()
        and len(specs) == 57,
        "Endpoint coverage",
    )
    for key, r in records.items():
        check(r["nct_id"] == groups[key[0]]["nct_id"], "Trial identity")
        if key in specs:
            check(
                all(r[k] == specs[key][k] for k in ("measure", "meaning")),
                "Endpoint identity",
            )
        else:
            check(
                r["endpoint"] in {"incomplete", "left_ae", "serious", "deaths"}
                and r["measure"] == "people",
                "Unidentified safety row",
            )
        risk_row(r)
    check(
        all((k, "incomplete") in records and (k, "serious") in records for k in groups),
        "Check safety and flow",
    )
    other = data("supplement")
    npeople = sum(r["measure"] == "people" for r in records.values())
    check(npeople == 91 and len(other) == 23, "Patient counts")
    check(len(data("sensitivity")) == 8, "Scenario count")
    for r in other + data("sensitivity"):
        check_risk(r)
    print(
        f"{len(selected)} additional registrations, {len(groups)} comparisons, {len(records)} registry rows, {npeople + len(other)} risk contrasts"
    )


def sources():
    reports = unique(data("papers"), "study")
    expected = unique(tsv("extension/sources.tsv"), "study")
    check(
        len(reports) == 63
        and reports.keys() == expected.keys()
        and all(
            r["pmid"] == expected[k]["pmid"] and SHA.fullmatch(r["text_sha256"])
            for k, r in reports.items()
        ),
        "Report selection",
    )
    for col in ("pmid", "doi"):
        unique(list(reports.values()) + read_csv(verify.DATA / "papers.csv"), col)
    flagged = {
        k for k, r in reports.items() if r["nlm_notices"] or r["crossref_notices"]
    }
    check(
        flagged
        == {
            "leep",
            "ecko",
            "kreview",
            "nebraska",
            "ginkreview",
            "qgst",
            "roti",
            "pulse",
            "vit_d3",
            "more",
            "starr",
        },
        "Review corrections",
    )
    for table, total in [("notices", len(reports)), ("citation_notices", 176)]:
        rows = data(table)
        check(
            sum(int(r["records"]) for r in rows) == 74926
            and all(
                int(r["papers_screened"]) == total
                and r["matches"] == "0"
                and not r["match_ids"]
                for r in rows
            ),
            "Review notice matches",
        )
    cells = data("numeric")
    pmcs = {k: r["pmc"] for k, r in reports.items()}
    pmcs["qgst_corr"] = "PMC9288847"
    check(
        len(cells) == 39
        and len({r["pmc"] for r in cells}) == 13
        and all(r["pmc"] == pmcs[r["study"]] for r in cells),
        "Numeric sources",
    )
    print(
        f"{len(reports)} additional reports, {len(cells)} numerical checks, {len(flagged)} metadata flags"
    )


def access():
    forms, us, eng, info = [
        unique(data(n), "id") for n in ("forms", "us", "england", "labels")
    ]
    check(
        len(forms) == 18
        and len(us) == 11
        and len(eng) == 17
        and us.keys() == info.keys()
        and forms.keys() == us.keys() | eng.keys(),
        "Formulation coverage",
    )
    verify.check_prices(forms, us, eng, info)
    check(
        [sum(int(r[k]) for r in us.values()) for k in ("linked_ndcs", "priced_ndcs")]
        == [102, 137],
        "Check linked packages",
    )
    declarations = data("supplements")
    check(
        Counter((int(r["dsld"]), r["ingredient"]) for r in declarations)
        == Counter((n, v) for n, items in products.LABELS.items() for v in items),
        "Supplement declarations",
    )
    for r in declarations:
        check(
            float(r["units_per_serving"]) > 0
            and r["unit"] in ("mg", "mcg")
            and float(r["amount_per_serving"]) > 0
            and r["link"] == "https://dsld.od.nih.gov/label/" + r["dsld"],
            "Serving or unit",
        )
    check(
        availability.all_prices()[1:] == (52, 35, 87)
        and availability.render() == (FOLDER / "PRODUCTS.md").read_text(),
        "Update product comparison",
    )
    print(f"{len(forms)} new formulations, {len(products.LABELS)} supplement labels")


def same_file(path):
    ref = FOLDER / path.name
    if path.read_bytes() == ref.read_bytes():
        return
    # Only the last few places of derived floats can depend on the platform.
    allowed = {
        "records.csv": {"low_pp", "high_pp"},
        "supplement.csv": {"low_pp", "high_pp"},
        "sensitivity.csv": {"low_pp", "high_pp"},
        "density.csv": {"approx_p", "se", "max_abs_t_rounded"},
        "diagnoses.csv": {"qgst_low", "qgst_high", "ginkgo_low", "ginkgo_high"},
        "mycelium.csv": {"lower", "upper", "standard_error"},
        "rotigotine.csv": {"min_f"},
        "resveratrol.csv": {"lower", "upper", "se"},
        "four_groups.csv": {"recalculated_f", "min_f", "max_f"},
    }.get(path.name)
    check(allowed, f"{path.name} changed")
    for i, (x, y) in enumerate(zip(read_csv(path), read_csv(ref), strict=True), 2):
        check(list(x) == list(y), f"{path.name} schema change")
        for field in x:
            if x[field] != y[field]:
                check(
                    field in allowed
                    and math.isclose(
                        float(x[field]), float(y[field]), abs_tol=1e-11, rel_tol=0
                    ),
                    f"{path.name} {i} {field} changed",
                )


def recalc(tmp, cache):
    if cache is None:
        for name in ("records.csv", "papers.csv", "numeric.csv"):
            shutil.copyfile(FOLDER / name, tmp / name)
        save_csv(
            tmp / "coverage.csv", list(coverage_check.aggregate(data("protocols")))
        )
    else:
        coverage_check.run(cache / "expanded", tmp)
        linkage.run(cache / "expanded", tmp)
        papers.run(cache / "papers", tmp, extension=True)
        notices.run(cache / "papers", tmp, False)
        citations.run(cache / "papers", tmp)
        products.run(cache / "dsld", tmp)
        source = cache / "sources"
        market.prepare(source, False)
        forms = data("forms")
        save_csv(tmp / "us.csv", market.us(source, forms))
        save_csv(tmp / "england.csv", market.england(source, forms))
        labels.fetch(cache / "labels", tmp, download=False)
    expanded.run(tmp, cache / "trials" if cache else None)
    sensitivity.run(tmp)
    diagnoses.run(tmp)
    consistency.run(tmp, cache / "papers" if cache else None)
    expected = {p.name for p in FOLDER.glob("*.csv")} - {"forms.csv", "map.csv"}
    if cache is None:
        expected -= {
            name + ".csv"
            for name in (
                "citations",
                "citation_notices",
                "england",
                "labels",
                "notices",
                "protocols",
                "supplements",
                "timing",
                "us",
            )
        }
    else:
        expected.update(("timing.sha256", "protocols.sha256"))
    check({p.name for p in tmp.iterdir()} == expected, "Incomplete replay")
    for path in sorted(tmp.iterdir()):
        same_file(path)


def run(cache=None):
    check(
        verify.manifest() == (HERE / "SHA256SUMS").read_text(),
        "First review inputs changed",
    )
    check(
        manifest() == (FOLDER / "SHA256SUMS").read_text(),
        "Extended review inputs changed",
    )
    timing_check()
    extractions()
    sources()
    access()
    archive_check.validate(cache)
    trails.validate(cache)
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(StringIO()):
        recalc(Path(tmp), cache)
    print(
        "Extension source replay passed"
        if cache
        else "Extension aggregate replay passed"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Root of an existing dated cache")
    run(p.parse_args().cache)
