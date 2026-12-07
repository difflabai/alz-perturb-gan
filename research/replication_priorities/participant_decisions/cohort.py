"""Rebuild aggregate cells from the original, checksummed participant release."""

import argparse
import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from statistics import mean, median

from clinical_events.evaluate import table

URL = "https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0283449.s005&type=supplementary"
SHA = "8d41e8a80a7fd9b7c24f22842add543e2afa298ff264b1b93e0a9f3f6bb19089"


def records(raw, write):
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    cut = median(float(r["DAD"]) for r in rows if r["group"] == "3")
    changes = {"development": [], "evaluation": []}
    for r in rows:
        cohort = {"1": "evaluation", "3": "development"}[r["group"]]
        recall = float(r["J62"]) - float(r["J6"])
        function = float(r["DAD2"]) - float(r["DAD"])
        instrumental = float(r["IADL2"]) - float(r["IADL"])
        changes[cohort].append((recall, function, instrumental))
        profile = "higher DAD" if float(r["DAD"]) > cut else "lower DAD"
        yield cohort, profile, profile, profile, int(recall > 0 and function > 0)
    summary = []
    for cohort, group in changes.items():
        memory_only = sum(m > 0 and d <= 0 for m, d, i in group)
        function_only = sum(m <= 0 and d > 0 for m, d, i in group)
        both = sum(m > 0 and d > 0 for m, d, i in group)
        neither = len(group) - memory_only - function_only - both
        summary.append(
            [
                cohort,
                len(group),
                cut,
                memory_only,
                function_only,
                both,
                neither,
                sum(i > 0 for m, d, i in group),
                *[f"{mean(v):.6f}" for v in zip(*group, strict=True)],
            ]
        )
    table(
        HERE / "paired.csv",
        [
            "cohort",
            "n",
            "development_DAD_median",
            "recall_only",
            "DAD_only",
            "both",
            "neither",
            "IADL_improved",
            "mean_recall_change",
            "mean_DAD_change",
            "mean_IADL_change",
        ],
        summary,
        write,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source", type=Path, help="Optional local copy of the published supplement"
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=45) as stream:
            raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError(
            "Published data differ from the version specified in the analysis"
        )
    cells = Counter()
    for cohort, profile, simple, alternative, event in records(raw, args.write):
        cells[cohort, profile, simple, alternative, event] += 1
    keys = sorted({c[:4] for c in cells})
    data = [
        [*key, cells[key + (1,)], cells[key + (0,)] + cells[key + (1,)]] for key in keys
    ]
    table(
        HERE / "cells.csv",
        ["cohort", "profile", "simple", "alternative", "events", "n"],
        data,
        args.write,
    )
    labels = sorted({key[1] for key in keys if key[0] == "development"})
    dev = []
    for profile in labels:
        matched = [r for r in data if r[0] == "development" and r[1] == profile]
        dev.append([profile, sum(r[4] for r in matched), sum(r[5] for r in matched)])
    table(HERE / "development.csv", ["profile", "events", "n"], dev, args.write)


if __name__ == "__main__":
    main()
