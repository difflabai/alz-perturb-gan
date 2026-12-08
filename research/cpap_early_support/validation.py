"""Verify validation denominators and adjusted odds from the original UK supplement."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path
from urllib.request import urlopen

from source import save

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12015089.1/thorax-80-5-s001.pdf"
SHA = "c8d4c159ec9293a071f0529462f87734589bb3e3c6889c6829f096c18318fc0e"


def extract(payload):
    assert hashlib.sha256(payload).hexdigest() == SHA
    pages = (
        subprocess.run(
            ["pdftotext", "-f", "60", "-l", "61", "-layout", "-", "-"],
            input=payload,
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .split("\f")
    )
    assert re.search(r"2019\s+2021\s+\(n=100\)\s+\(n=100\)", pages[0])
    n1, n2 = map(
        int,
        re.search(
            r"adherent to\s+(\d+)\s+(\d+)\s+CPAP at three months", pages[0]
        ).groups(),
    )
    assert (n1, n2) == (42, 40)
    rows = []
    for category, est, lo, hi in re.findall(
        r"(Falling use|Rising use|No use|Upward drift|Downward drift)\s+([\d.]+)\s+([\d.]+)-([\d.]+)",
        pages[1],
    ):
        rows.append(
            {
                "class": category,
                "reference": "Good use",
                "outcome": "adherent",
                "adjusted_odds_ratio": est,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    assert len(rows) == 5
    return rows, [
        {"year": year, "n": 100, "underuse": 100 - adherent}
        for year, adherent in ((2019, n1), (2021, n2))
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.pdf:
        payload = args.pdf.read_bytes()
    else:
        with urlopen(URL, timeout=30) as res:
            payload = res.read()
    odds, counts = extract(payload)
    save("validation_odds.csv", odds, args.write)
    save("validation_counts.csv", counts, args.write)
