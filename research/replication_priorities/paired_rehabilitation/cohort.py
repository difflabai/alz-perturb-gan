"""Reconstruct same-person rehabilitation responses from a digest-checked public workbook."""

import argparse
import hashlib
import io
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aerobic_rehabilitation.cohort import SHA256, URL, dad, participants
from clinical_events.evaluate import read, table

PREVIOUS = HERE.parent / "aerobic_rehabilitation"
RANDOMIZED = {"active": 39, "control": 37}


def observations(book):
    for identifier, base, last in participants(book):
        arm = {"AEx": "active", "ST": "control"}[base["Arm"]]
        stratum = {0.5: 0, 1: 1}[base["GLOBALCDR_BL"]]
        x, n = dad(base)
        final = dad(last)
        maintained = None if final is None else final[0] * n >= x * final[1]
        start, end = base["Delay_Memr"], last["Delay_Memr"]
        delta = None if "NA" in (start, end) else end - start
        recall = None if delta is None else delta >= 0
        outcomes = {
            "primary": (maintained, recall),
            "strict recall gain": (maintained, None if delta is None else delta > 0),
        }
        if start != "NA" and start > 0:
            outcomes["nonzero baseline recall"] = (maintained, recall)
        yield (
            identifier,
            arm,
            stratum,
            outcomes,
            {"zero baseline delayed recall": start == 0},
        )


def state(value):
    return "unknown" if value is None else ("yes" if value else "no")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        req = Request(
            URL, headers={"User-Agent": "rehabilitation-outcomes-research/1.0"}
        )
        with urlopen(req, timeout=45) as stream:
            raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Workbook digest mismatch")
    with io.BytesIO(raw) as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        rows = list(observations(book))
        book.close()
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError("Duplicate participant")
    cross = Counter()
    flags = Counter()
    strata = defaultdict(list)
    people = Counter()
    outcomes = set()
    for identifier, arm, stratum, cases, items in rows:
        people[arm] += 1
        for label, (first, second) in cases.items():
            outcomes.add(label)
            cross[label, arm, state(first), state(second)] += 1
        for label, flag in items.items():
            flags[arm, label, "yes" if flag else "no"] += 1
        digest = hashlib.sha256(("rehab-capacity-v1|" + identifier).encode()).digest()
        strata[arm, stratum].append((digest, *cases["primary"]))
    for arm, n in RANDOMIZED.items():
        if people[arm] > n:
            raise ValueError("Records exceed randomized arm")
        if n > people[arm]:
            for label in outcomes:
                cross[label, arm, "unknown", "unknown"] += n - people[arm]
    table(
        HERE / "patterns.csv",
        ["endpoint", "arm", "first", "second", "people"],
        [[*key, n] for key, n in sorted(cross.items())],
        args.write,
    )
    table(
        HERE / "context.csv",
        ["arm", "measure", "value", "people"],
        [[*key, n] for key, n in sorted(flags.items())],
        args.write,
    )
    groups = []
    for (arm, stratum), members in sorted(strata.items()):
        for fold in (0, 1):
            sample = sorted(members)[fold::2]
            groups.append(
                [
                    fold,
                    arm,
                    stratum,
                    len(sample),
                    sum(bool(x) for _, x, _ in sample),
                    sum(bool(y) for _, _, y in sample),
                    sum(bool(x and y) for _, x, y in sample),
                ]
            )
    table(
        HERE / "cells.csv",
        ["fold", "arm", "stratum", "n", "first", "second", "both"],
        groups,
        args.write,
    )
    for fold in (0, 1):
        first = read(PREVIOUS / f"fold{fold}" / "development.csv")
        expected = [(f"{a}_{s}", n, f) for j, a, s, n, f, _, _ in groups if j == fold]
        if expected != [(r["profile"], int(r["n"]), int(r["events"])) for r in first]:
            raise ValueError(
                "First endpoint or fold differs from previous trial analysis"
            )
        for label, index in [("second", 5), ("both", 6)]:
            folder = HERE / f"fold{fold}" / label
            if args.write:
                folder.mkdir(parents=True, exist_ok=True)
            table(
                folder / "development.csv",
                ["profile", "n", "events"],
                [[f"{r[1]}_{r[2]}", r[3], r[index]] for r in groups if r[0] == fold],
                args.write,
            )


if __name__ == "__main__":
    main()
