"""Reconstruct the randomized functional outcome cells from the published workbook."""

import argparse
import hashlib
import io
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import Request, urlopen

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import table

URL = "https://dataverse.harvard.edu/api/access/datafile/2970096"
SHA256 = "0f6fa60e2322737269d4adb04e83a8a0cc7179b6363a472d0b0c41fe98c2afad"


def dad(visit):
    yes, na = visit["DAD_Assess_Total"], visit["DAD.NA"]
    if (yes, na) == ("NA", "NA"):
        return None
    if not (0 <= yes <= 40 - na and 0 <= na < 40):
        raise ValueError("Invalid DAD item counts")
    return yes, 40 - na


def participants(book):
    sheet = iter(book["ADEPT_Data.csv"].values)
    header = next(sheet)
    visits = defaultdict(dict)
    for values in sheet:
        row = dict(zip(header, values, strict=True))
        person = row["IDn"]
        time = row["Timepoint"]
        if time in visits[person]:
            raise ValueError("Duplicate visit")
        visits[person][time] = row
    for person, times in visits.items():
        yield person, times["Baseline"], times["Week_26"]


def records(book):
    for person, baseline, last in participants(book):
        arm = {"AEx": "active", "ST": "control"}[baseline["Arm"]]
        priority = {0.5: 0, 1: 1}[baseline["GLOBALCDR_BL"]]
        x, n = dad(baseline)
        score = dad(last)
        if score is None:
            response, change = None, None
        else:
            y, m = score
            response = int(y * n >= x * m)
            change = 100 * (y / m - x / n)
        yield person, arm, priority, response, {"DAD percentage point change": change}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, help="Local copy of the original workbook")
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        request = Request(
            URL, headers={"User-Agent": "ADEPT-research-reproduction/1.0"}
        )
        with urlopen(request, timeout=45) as stream:
            raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Source workbook digest differs")
    with io.BytesIO(raw) as source:
        book = load_workbook(source, read_only=True, data_only=True)
        observations = list(records(book))
        book.close()
    if len({row[0] for row in observations}) != len(observations):
        raise ValueError("Duplicate participant")
    groups = defaultdict(list)
    for identifier, arm, priority, response, changes in observations:
        digest = hashlib.sha256(("rehab-capacity-v1|" + identifier).encode()).digest()
        groups[arm, priority].append((digest, response, changes))
    cells = []
    measures = []
    for (arm, priority), members in sorted(groups.items()):
        ordered = sorted(members, key=lambda r: r[0])
        for fold in (0, 1):
            sample = ordered[fold::2]
            cells.append(
                [
                    fold,
                    arm,
                    priority,
                    len(sample),
                    sum(r[1] is not None for r in sample),
                    sum(r[1] == 1 for r in sample),
                ]
            )
        for outcome in members[0][2]:
            values = [r[2][outcome] for r in members if r[2][outcome] is not None]
            measures.append(
                [
                    arm,
                    priority,
                    outcome,
                    len(values),
                    f"{mean(values):.8f}" if values else "",
                ]
            )
    table(
        HERE / "cells.csv",
        ["fold", "arm", "priority", "n", "assessed", "events"],
        cells,
        args.write,
    )
    table(
        HERE / "secondary.csv",
        ["arm", "priority", "measure", "assessed", "mean_change"],
        measures,
        args.write,
    )
    for fold in (0, 1):
        folder = HERE / f"fold{fold}"
        if args.write:
            folder.mkdir(exist_ok=True)
        train = [
            [f"{arm}_{priority}", n, e]
            for f, arm, priority, n, observed, e in cells
            if f == fold
        ]
        table(folder / "development.csv", ["profile", "n", "events"], train, args.write)


if __name__ == "__main__":
    main()
