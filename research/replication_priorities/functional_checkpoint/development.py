"""Rebuild the two training groups from the original trial without reading target outcomes."""

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from clinical_events.evaluate import table

import pyreadstat

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC4401690.1/pone.0121478.s003.sav"
SHA256 = "a9e829071cf0445e6ca7ac702bfebda6299e56aa905e4c0b1695dc4b2ae4b8fa"
EXPECTED = 30


def measurements(path):
    cols = ["Patientennummer", "Messzeitpunkt_Nummer", "ADCS_ges"]
    records, _ = pyreadstat.read_sav(path, usecols=cols)
    visits = records.pivot(index=cols[0], columns=cols[1], values=cols[2]).astype(
        "Float64"
    )
    return pd.DataFrame(
        {"checkpoint": visits[2] < visits[1], "shortfall": visits[3] < visits[1]}
    )


def source_file(path):
    if not path.exists():
        request = Request(URL, headers={"User-Agent": "difflab-study-reproduction/1"})
        with urlopen(request, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected download digest")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected source digest")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Path to the trial file, downloaded if missing"
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = measurements(source_file(args.source))
    if len(rows) != EXPECTED or not rows.index.is_unique or rows.index.hasnans:
        raise ValueError("Unexpected participant inventory")
    counts, flow = [], []
    for profile in (0, 1):
        members = rows.loc[rows.checkpoint == profile, "shortfall"]
        assessed = members.dropna()
        counts.append([profile, len(assessed), int(assessed.sum())])
        flow.append([profile, len(members), len(assessed)])
    flow.append(
        [
            "unavailable",
            int(rows.checkpoint.isna().sum()),
            int(rows.loc[rows.checkpoint.isna(), "shortfall"].notna().sum()),
        ]
    )
    table(HERE / "development.csv", ["profile", "n", "events"], counts, args.write)
    table(
        HERE / "source_flow.csv",
        ["profile", "participants", "outcome_available"],
        flow,
        args.write,
    )


if __name__ == "__main__":
    main()
