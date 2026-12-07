"""Count paired changes in recall, caregiver ratings and self-reported function."""

import argparse
import csv
import hashlib
import io
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import table
from participant_decisions.cohort import SHA, URL


def direction(before, after):
    delta = Decimal(after) - Decimal(before)
    if delta > 0:
        return "higher"
    return "lower" if delta < 0 else "unchanged"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source", type=Path, help="Local copy of the Mraz participant CSV"
    )
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    if args.source:
        raw = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=45) as stream:
            raw = stream.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Mraz source digest differs")
    counts = Counter()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        program = {"1": "memory strategy", "3": "cognitive stimulation"}[row["group"]]
        counts[
            (
                program,
                *(
                    direction(row[before], row[after])
                    for before, after in (
                        ("J6", "J62"),
                        ("DAD", "DAD2"),
                        ("IADL", "IADL2"),
                    )
                ),
            )
        ] += 1
    table(
        HERE / "function_agreement.csv",
        ["program", "recall", "caregiver_DAD", "self_report_Lawton", "participants"],
        [[*key, n] for key, n in sorted(counts.items())],
        args.write,
    )


if __name__ == "__main__":
    main()
