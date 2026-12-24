"""Recompute trial safety and resveratrol tables from the public aggregates or from source files."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from collections import Counter
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import adverse
import resveratrol_check
import safety_display
import safety_sources
import verify
import verify_extension
from adverse import DEST
from registry import HERE, check, read_csv


def manifest():
    return "".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(DEST.iterdir())
        if p.suffix in {".tsv", ".csv"}
    )


def coverage(folder):
    pairs = read_csv(folder / "comparison.csv")
    records = read_csv(folder / "terms.csv")
    selected = read_csv(folder / "adjusted.csv")
    totals = Counter(
        {
            k: sum(int(r[k]) for r in pairs)
            for k in (
                "zero_both",
                "crude_below_05",
                "pair_below_05",
                "all_below_05",
                "increases",
                "decreases",
            )
        }
    )
    check(
        totals
        == {
            "zero_both": 962,
            "crude_below_05": 146,
            "pair_below_05": 40,
            "all_below_05": 24,
            "increases": 24,
            "decreases": 5,
        },
        "Counts in text",
    )
    check(
        Counter(r["kind"] for r in records) == {"serious": 8134, "other": 1573}, "Scope"
    )
    check(
        len(pairs) == 75
        and len({r["nct_id"] for r in pairs}) == 68
        and len({r["nct_id"] for r in pairs if int(r["tests"])}) == 65,
        "Registration count",
    )
    check(
        {r["comparison"] for r in pairs if not int(r["tests"])}
        == {"twins", "lungvital", "memory"},
        "Absent comparisons",
    )
    check(
        {r["comparison"] for r in pairs if r["serious_terms"] == "0"}
        == {"memory", "amox", "calibrex", "cedar", "cilo", "elder", "met_mci"},
        "No serious terms",
    )
    check(
        {r["comparison"] for r in pairs if r["other_terms"] == "0"} == {"memory"},
        "No other terms",
    )
    check(sum(r["threshold_percent"] == "5" for r in pairs) == 43, "Threshold count")
    both = [r for r in records if r["events_treated"] and r["events_control"]]
    repeat = [
        r
        for r in both
        if any(int(r["events_" + arm]) > int(r[arm]) for arm in ("treated", "control"))
    ]
    check(len(both) == 3412 and len(repeat) == 488, "Episode counts")
    check(
        len(selected) == 40
        and len({r["comparison"] for r in selected}) == 23
        and all(r["kind"] == "other" for r in selected),
        "Selected trials",
    )
    material = [r for r in selected if r["size"] == "1"]
    check(
        len(material) == 29
        and sum(float(r["all_holm"]) < 0.05 for r in material) == 19,
        "Selection counts",
    )
    check(
        Counter(r["comparison"] for r in read_csv(folder / "denominators.csv"))
        == {"dha": 3, "vital": 2, "traverse": 1, "respond": 7},
        "Unusual denominators",
    )
    check(len(read_csv(folder / "resveratrol.csv")) == 8, "US reporting coverage")
    check(
        sum(float(r["pair_holm"]) < 0.05 for r in read_csv(folder / "resveratrol.csv"))
        == 1,
        "US symptom search",
    )
    check(len(read_csv(folder / "symptom_counts.csv")) == 20, "Article counts")
    limits = read_csv(folder / "tipping.csv")
    check(
        len(limits) == 9
        and [
            r["extra_loss_treated"]
            for r in limits
            if r["assumption"] == "extra_loss_treated"
        ]
        == ["4.48", "5.99366127534", "23.2"],
        "Sensitivity text",
    )
    xml = ET.parse(folder / "symptoms.svg")
    check(len(xml.findall(".//{*}circle")) == 13, "Chart rows")


def replay(cache=None):
    for directory, expected in [
        (HERE, verify.manifest()),
        (DEST.parent, verify_extension.manifest()),
        (DEST, manifest()),
    ]:
        check(
            (directory / "SHA256SUMS").read_text() == expected,
            "Input or results changed in " + directory.name,
        )
    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        if cache:
            safety_sources.verify(cache)
        else:
            for name in ("terms.csv", "arms.csv"):
                shutil.copyfile(DEST / name, scratch / name)
        adverse.run(scratch, cache / "trials" if cache else None)
        resveratrol_check.run(scratch)
        safety_display.render(scratch)
        coverage(scratch)
        expected_files = {
            p.name for p in DEST.glob("*.csv") if p.name != "sources.csv"
        } | {"RESULTS.md", "symptoms.svg"}
        check(
            {p.name for p in scratch.iterdir()} == expected_files,
            "Missing or unexpected replay output",
        )
        for name in sorted(expected_files):
            check(
                (scratch / name).read_bytes() == (DEST / name).read_bytes(),
                "Replay disagrees in " + name,
            )
        print(f"{len(expected_files)} files matched. Checked inputs and summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Root of the optional source cache")
    replay(parser.parse_args().cache)
