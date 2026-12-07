"""Recover target trial allocation, pretreatment severity, and observed functional success."""

import argparse
import hashlib
import io
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from urllib.request import Request, urlopen

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aerobic_rehabilitation import cohort as trial
from clinical_events.evaluate import read, table

EXPECTED = 76
PUBLIC = RANDOMIZED = {"active": 39, "control": 37}
SAME_SCALE = True


def records(book):
    for person, base, end in trial.participants(book):
        marker = base["MMSE"]
        if marker == "NA" or marker is None:
            marker = None
        start, finish = trial.dad(base), trial.dad(end)
        kept = (
            finish[0] * start[1] >= start[0] * finish[1] if finish and start else None
        )
        yield person, {"AEx": "active", "ST": "control"}[base["Arm"]], marker, kept


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(
            Request(trial.URL, headers={"User-Agent": "difflab-reproduction/1"}),
            timeout=90,
        ) as stream:
            raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != trial.SHA256:
        raise ValueError("Target workbook checksum mismatch")
    book = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    try:
        people = list(records(book))
    finally:
        book.close()
    if len(people) != EXPECTED or len({r[0] for r in people}) != EXPECTED:
        raise ValueError("Unexpected participant inventory")
    cutoffs = {"local": median([r[2] for r in people if r[2] is not None])}
    if SAME_SCALE:
        cutoffs["source"] = float(
            read(HERE / "source_cutoff.csv")[0]["baseline_median"]
        )
    cells = []
    for label, cut in cutoffs.items():
        for arm, total in RANDOMIZED.items():
            by_group = defaultdict(list)
            participants = [r for r in people if r[1] == arm]
            if len(participants) != PUBLIC[arm]:
                raise ValueError("Unexpected arm count")
            for _, _, marker, response in participants:
                group = "unknown" if marker is None else str(int(marker <= cut))
                by_group[group].append(response)
            by_group["unknown"].extend([None] * (total - len(participants)))
            for group in ("0", "1", "unknown"):
                ys = by_group[group]
                cells.append(
                    [
                        label,
                        cut,
                        arm,
                        group,
                        len(ys),
                        sum(y is not None for y in ys),
                        sum(y == 1 for y in ys),
                    ]
                )
    table(
        HERE / "target_cells.csv",
        [
            "cutoff_rule",
            "cutoff",
            "arm",
            "lower",
            "randomized",
            "assessed",
            "successes",
        ],
        cells,
        args.write,
    )


if __name__ == "__main__":
    main()
