"""Rebuild the public trial panel from the three frozen Git revisions."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from functools import cache
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import ARMS, read, rendered, table

BASE = "research/replication_priorities"
SPEC_SHA = "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a"
MODELS = (
    ("primary", "positive"),
    ("primary", "continuous"),
    ("challenger", "positive"),
)


def arm_rows(rows):
    indexed = {r["arm"]: r for r in rows}
    if len(rows) != 2 or set(indexed) != set(ARMS):
        raise ValueError("Expected one active and one control row")
    return [indexed[a] for a in ARMS]


def select_counts(rows, study):
    selector = study["row_selector"]
    if selector:
        conditions = dict(part.split("=", 1) for part in selector.split("|"))
        rows = [
            r for r in rows if all(r[key] == value for key, value in conditions.items())
        ]
    columns = [
        study[c]
        for c in (
            "active_events_column",
            "active_n_column",
            "control_events_column",
            "control_n_column",
        )
    ]
    if not any(columns):
        return [r[key] for r in arm_rows(rows) for key in ("events", "total")]
    if len(rows) != 1 or not all(columns):
        raise ValueError(f"Ambiguous target rows or fields for {study['comparison']}")
    return [rows[0][c] for c in columns]


def assemble(checkouts):
    revisions = {r["disease"]: r for r in read(HERE / "revisions.csv")}
    if checkouts.keys() - revisions.keys():
        raise ValueError("Unknown disease checkout")

    @cache
    def source(disease, relative):
        rev = revisions[disease]
        path = f"{BASE}/{relative}"
        if disease in checkouts:
            return subprocess.check_output(
                ["git", "show", f"{rev['commit']}:{path}"], cwd=checkouts[disease]
            )
        url = f"https://raw.githubusercontent.com/{rev['repository']}/{rev['commit']}/{path}"
        with urlopen(url, timeout=40) as stream:
            return stream.read()

    @cache
    def rows(disease, path):
        return list(csv.DictReader(io.StringIO(source(disease, path).decode())))

    for disease in revisions:
        raw = source(disease, "inputs/formulation.json")
        if (
            hashlib.sha256(raw).hexdigest() != SPEC_SHA
            or json.loads(raw)["release"] != "0.16.2"
        ):
            raise ValueError(f"Different frozen ALZ reference in {disease}")

    output = []
    for study in read(HERE / "studies.csv"):
        disease, folder = study["disease"], study["folder"]
        development = arm_rows(rows(disease, f"{folder}/development.csv"))
        counts = [r[key] for r in development for key in ("events", "total")]
        target = rows(disease, f"{folder}/{study['evaluation_file']}")
        counts.extend(select_counts(target, study))
        counts = list(map(int, counts))
        if any(
            n <= 0 or not 0 <= e <= n
            for e, n in zip(counts[::2], counts[1::2], strict=True)
        ):
            raise ValueError("Invalid trial counts")
        risks = []
        for setting, readout in MODELS:
            fits = [
                arm_rows(rows(disease, f"{folder}/enriched_{setting}_{seed}.csv"))
                for seed in (22, 251)
            ]
            for group in zip(*fits, strict=True):
                rates = [float(r[readout + "_risk"]) for r in group]
                if any(not 0 <= rate <= 1 for rate in rates):
                    raise ValueError("Invalid event probability")
                risks.append(mean(rates))
        output.append(
            [
                *[
                    study[c]
                    for c in ("disease", "comparison", "role", "development_family")
                ],
                *counts,
                *rendered(risks),
            ]
        )
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--checkout",
        action="append",
        nargs=2,
        metavar=("DISEASE", "REPO"),
        default=[],
        help="Read the pinned commits from a local clone, e.g. --checkout alz ./alz-perturb-gan",
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    header = ["disease", "comparison", "role", "development_family"]
    header.extend(
        f"{phase}_{arm}_{key}"
        for phase in ("source", "target")
        for arm in ARMS
        for key in ("events", "n")
    )
    header.extend(
        f"{setting}_{scale}_{arm}" for setting, scale in MODELS for arm in ARMS
    )
    table(HERE / "panel.csv", header, assemble(dict(args.checkout)), args.write)


if __name__ == "__main__":
    main()
