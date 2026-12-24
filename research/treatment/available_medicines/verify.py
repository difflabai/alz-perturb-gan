"""Replay the aggregate audit offline. --cache also repeats extraction from pinned files."""

from __future__ import annotations

import argparse
import contextlib
import math
import re
import shutil
import tempfile
from collections import Counter
from datetime import date
from decimal import Decimal
from hashlib import sha256
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree as ET

import access
import appraise
import counts
import extract
import freedom
import market
import plot
import pressure
import registry
import screen
from registry import HERE, check, read_csv, save_csv

DATA = HERE / "tables"
SHA = re.compile("[a-f0-9]{64}")
NCT = re.compile("NCT[0-9]{8}")


def inputs():
    return sorted(
        [
            *HERE.glob("*.csv"),
            *HERE.glob("*.tsv"),
            *DATA.glob("*.csv"),
            *DATA.glob("*.json"),
        ]
    )


def manifest():
    return "".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE).as_posix()}\n"
        for p in inputs()
    )


def unique(rows, field):
    idx = {r[field]: r for r in rows}
    check(len(idx) == len(rows) > 0 and "" not in idx, f"Missing or repeated {field}")
    return idx


def check_risk(row):
    estimate = counts.difference(*appraise.arms(row))
    for k, expected in zip(
        ("difference_pp", "low_pp", "high_pp"), estimate, strict=True
    ):
        check(
            math.isclose(float(row[k]), expected, abs_tol=1e-11, rel_tol=0),
            f"Inconsistent {k}",
        )


def registrations():
    main = unique(read_csv(DATA / "registry.csv"), "nct_id")
    also = unique(read_csv(DATA / "additional.csv"), "nct_id")
    check(
        len(main) == 1661 and len(also) == 11 and not main.keys() & also.keys(),
        "Check overlap or snapshot",
    )
    for name, x in {**main, **also}.items():
        check(NCT.fullmatch(name) and x["allocation"] == "RANDOMIZED", "Registration")
        check(
            name in also or x["has_results"] == "True",
            "Search unexpected missing results",
        )
        check(
            all(SHA.fullmatch(x[k + "_sha256"]) for k in ["protocol", "results"]),
            "Registry fingerprints",
        )
        date.fromisoformat(x["last_update"])
    screened = unique(read_csv(DATA / "screen.csv"), "nct_id")
    check(main.keys() == screened.keys(), "Incomplete screening")
    hits = set()
    for k, r in screened.items():
        q = r["queries"].split("|")
        check(
            main[k]["queries"] == r["queries"]
            and q == [v for v in registry.QUERIES if v in q],
            "Query membership",
        )
        check(r["product"] in ("0", "1"), "Product type")
        if r["names"]:
            check(set(r["names"].split("|")) <= screen.TERMS.keys(), "Term selection")
        if r["primary"]:
            check(
                set(r["primary"].split("|")) <= set(r["title_hits"].split("|")),
                "Endpoint",
            )
        if r["product"] == "1" and r["names"] and r["title_hits"]:
            hits.add(k)
    ledger = unique(read_csv(HERE / "panel.csv"), "nct_id")
    check(hits == ledger.keys(), "Not all matches accounted for")
    check(
        Counter(r["type"] for r in ledger.values())
        == {"included": 17, "extension": 10, "other": 51, "pooled": 1},
        "Selection",
    )
    trials = set()
    for k, r in ledger.items():
        check(
            r["record"] == f"https://clinicaltrials.gov/study/{k}?tab=results",
            "NCT link",
        )
        if r["type"] in {"other", "pooled"}:
            check(r["focus"].strip(), "Missing reason")
        else:
            trials.add(k)
    groups = unique(extract.tsv("groups.tsv"), "id")
    names = {g["nct_id"] for g in groups.values()}
    check(
        len(names) == 43 and len(groups) == 46 and names & hits == trials,
        "Index comparisons",
    )
    check(
        all({**main, **also}[n]["has_results"] == "True" for n in names),
        "Outcome unavailable",
    )
    return groups


def risks(groups):
    records = appraise.index(read_csv(DATA / "records.csv"))
    check(
        len(records) == 253 and {k for k, key in records} == groups.keys(),
        "Outcome coverage",
    )
    spec = appraise.index(extract.tsv("extract.tsv"))
    check(
        {k for k, r in records.items() if r["source"] not in {"flow", "safety"}}
        == spec.keys(),
        "Unmapped endpoint",
    )
    n = 0
    for key, r in records.items():
        group = groups[key[0]]
        check(
            group["area"] == r["area"] and group["nct_id"] == r["nct_id"],
            "Source identity",
        )
        if key in spec:
            check(
                all(spec[key][c] == r[c] for c in ("label", "source", "measure")),
                "Changed selection",
            )
        check(min(int(r[v]) for v in ["n_treated", "n_control"]) > 0, "Empty risk set")
        if r["measure"] == "people":
            check_risk(r)
            check(not r["arm_subtraction"], "Count mixed with mean")
            n += 1
        else:
            check(
                all(not r[t] for t in ("difference_pp", "low_pp", "high_pp")),
                "Non-person denominator used as people",
            )
            val = float(r["treated"]) - float(r["control"])
            check(
                math.isfinite(val)
                and math.isclose(val, float(r["arm_subtraction"]), rel_tol=1e-12),
                "Subtraction",
            )
    extra = read_csv(DATA / "supplement.csv")
    check(n == 183 and len(extra) == 34, "Unexpected risk total")
    for r in extra:
        check_risk(r)
    links = unique(read_csv(DATA / "papers.csv"), "study")
    expected = unique(extract.tsv("sources.tsv"), "study")
    check(
        expected.keys() == links.keys()
        and all(
            links[k]["pmid"] == r["pmid"] and SHA.fullmatch(links[k]["text_sha256"])
            for k, r in expected.items()
        ),
        "Study identifiers",
    )
    unique(list(links.values()), "doi")
    unique(list(links.values()), "pmid")
    check(
        sum(bool(r["nlm_notices"] or r["crossref_notices"]) for r in links.values())
        == 11,
        "Review paper corrections",
    )
    checks = read_csv(DATA / "cell_checks.csv")
    check(
        len({r["pmcid"] for r in checks}) == 14
        and Counter(r["comparison"] for r in checks)
        == {"equal": 32, "rounded": 6, "compatible_union": 2},
        "Article comparison",
    )
    check(
        all(
            SHA.fullmatch(r["numeric_digest"])
            and links[r["trial"]]["pmc"] == r["pmcid"]
            for r in checks
        ),
        "Source tables",
    )
    notices = read_csv(DATA / "notices.csv")
    check(
        sum(int(r["records"]) for r in notices) == 74926
        and all(
            int(r["papers_screened"]) == len(links)
            and r["matches"] == "0"
            and not r["match_ids"]
            for r in notices
        ),
        "Notice review",
    )
    print(
        f"{len(groups)} comparisons, {len(records)} registry rows, {n + len(extra)} crude risk contrasts, {len(links)} indexed reports"
    )


def check_prices(forms, us, uk, labels):
    for k, r in us.items():
        check(
            r["ndc11"] == market.normalize(r["package"]) and not r["package_alert"],
            "Package ID or alert",
        )
        check(
            Decimal(r["usd"]) > 0
            and 0 < int(r["linked_ndcs"]) <= int(r["priced_ndcs"]),
            "Price or package count",
        )
        check(
            labels[k]["link"]
            == "https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid="
            + r["label_set"]
            and SHA.fullmatch(labels[k]["sha256"]),
            "Prescribing information",
        )
    for k, r in uk.items():
        check(
            forms[k]["england_code"] == r["bnf_code"]
            and int(r["items"]) > 0
            and Decimal(r["quantity"]) > 0,
            "Dispensing",
        )
        check(
            f"{Decimal(r['nic_gbp']) / Decimal(r['quantity']):.6f}"
            == r["gbp_per_unit"],
            "Net ingredient cost",
        )


def price_check():
    forms = unique(read_csv(HERE / "forms.csv"), "id")
    us, uk, labels = (
        unique(read_csv(DATA / f"{k}.csv"), "id") for k in ("us", "england", "labels")
    )
    check(
        len(us) == 30
        and len(uk) == 29
        and len(forms) == 34
        and forms.keys() == us.keys() | uk.keys()
        and us.keys() == labels.keys(),
        "Product coverage",
    )
    check_prices(forms, us, uk, labels)
    check(
        (HERE / "ACCESS.md").read_text() == access.render(), "Access table out of date"
    )
    check(
        (HERE / "risk.svg").read_text() == plot.render(DATA),
        "Comparison plot out of date",
    )
    ET.parse(HERE / "risk.svg")


def recalc(tmp, cache):
    """Only write to a temporary directory. The replay performs no downloads."""
    for file in ["registry.csv", "additional.csv"]:
        shutil.copyfile(DATA / file, tmp / file)
    if cache is None:
        for file in ("records", "screen", "papers", "labels"):
            shutil.copyfile(DATA / (file + ".csv"), tmp / (file + ".csv"))
        save_csv(
            tmp / "denominator.csv", screen.summarize(read_csv(tmp / "screen.csv"))
        )
    else:
        import crosscheck
        import labels
        import notices
        import papers

        registry.verify(cache / "trials", tmp)
        with contextlib.redirect_stdout(StringIO()):
            screen.main(cache / "trials", tmp)
        extract.run(cache / "trials", tmp)
        with contextlib.redirect_stdout(StringIO()):
            papers.run(cache / "papers", tmp)
        notices.run(cache / "papers", tmp, False)
        pressure.verify_sources(cache / "china", False)
        check(
            market.file_hash(cache / "fda" / "prolia_stats.pdf") == freedom.SHA256,
            "FDA review digest",
        )
        source = cache / "sources"
        market.prepare(source, False)
        forms = read_csv(HERE / "forms.csv")
        save_csv(tmp / "us.csv", market.us(source, forms))
        save_csv(tmp / "england.csv", market.england(source, forms))
        with contextlib.redirect_stdout(StringIO()):
            labels.fetch(cache / "labels", tmp, download=False)
    appraise.run(tmp)
    pressure.run(tmp)
    freedom.run(tmp)
    if cache is not None:
        crosscheck.run(cache / "papers", tmp)
    expected = {p.name for p in DATA.glob("*.csv")}
    if cache is None:
        expected -= {"cell_checks.csv", "notices.csv", "england.csv", "us.csv"}
    check({p.name for p in tmp.glob("*.csv")} == expected, "Replay coverage")
    for file in sorted(expected):
        a, b = read_csv(tmp / file), read_csv(DATA / file)
        check(len(a) == len(b), f"{file} length changed")
        for i, (x, y) in enumerate(zip(a, b, strict=True), 2):
            check(x.keys() == y.keys(), f"{file} schema changed")
            for k in x:
                if x[k] == y[k]:
                    continue
                # Small platform differences in floating-point arithmetic only.
                check(
                    k in {"low_pp", "high_pp", "log_interval_midpoint"}
                    and math.isclose(
                        float(x[k]), float(y[k]), abs_tol=1e-11, rel_tol=0
                    ),
                    f"{file} row {i} field {k} changed",
                )
    print("Source replay passed" if cache else "Aggregate replay passed")


def run(cache=None):
    check(
        manifest() == (HERE / "SHA256SUMS").read_text(),
        "Unexpected table or digest change",
    )
    risks(registrations())
    price_check()
    with tempfile.TemporaryDirectory() as tmp:
        recalc(Path(tmp), cache)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache", type=Path, help="Optional root with locally archived sources"
    )
    run(p.parse_args().cache)
