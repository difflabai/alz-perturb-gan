"""Check the group trial's means, dispersions and responder counts against its tables."""

import argparse
import json
import re
import subprocess
from pathlib import Path
from urllib.request import urlopen

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
URL = (
    "https://www.cambridge.org/core/journals/the-british-journal-of-psychiatry/article/"
    "efficacy-of-an-evidencebased-cognitive-stimulation-therapy-programme-for-people-"
    "with-dementia/D030CAAEB365529EFFEC888AB81D469E"
)


PDF = (
    "https://www.cambridge.org/core/services/aop-cambridge-core/content/view/"
    "D030CAAEB365529EFFEC888AB81D469E/S0007125000163020a.pdf"
)


def check(payload, pdf):
    document = BeautifulSoup(payload, "html.parser")
    tables = document.select("table")
    source = json.loads((ROOT / "source.json").read_text())
    n = [
        int(v)
        for v in re.findall(r"n\s*=\s*(\d+)", tables[0].get_text(" ", strip=True))[:2]
    ]
    if n[::-1] != source["randomized"]:
        raise ValueError("Group allocations differ")
    for outcome, label in (("adas", "ADAS"), ("qol", "QoL")):
        cells = next(
            c
            for tr in tables[1].select("tr")
            if (c := [t.get_text(" ", strip=True) for t in tr.select("td")])
            and c[0].startswith(label)
        )

        def pair(cell):
            return [float(v) for v in re.findall(r"[+-]?\d+(?:\.\d+)?", cell)[:2]]

        means, sds = zip(pair(cells[2]), pair(cells[1]), strict=True)
        s = source["outcomes"][outcome]
        if not (
            list(means) == s["change_mean"]
            and list(sds) == s["change_sd"]
            and pair(cells[3])[0] == s["adjusted"]
            and pair(cells[4]) == s["ci"]
        ):
            raise ValueError(f"Source summary differs for {outcome}")
    # The publisher's HTML omits Table 2's numbered endnotes. The PDF retains them.
    text = subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True, check=True
    ).stdout.decode()
    counts = [int(v) for v in re.findall(r"points improvement:\s*n[¼=]\s*(\d+)", text)]
    for i, key in enumerate(("at_least_zero", "at_least_four")):
        if counts[i::2][::-1] != source["reported_improvements"][key]:
            raise ValueError(f"Source responder counts differ: {counts}")
    print("Verified source means, SDs, intervals, denominators and responder counts")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--html", type=Path)
    p.add_argument("--pdf", type=Path)
    args = p.parse_args()
    check(
        args.html.read_bytes() if args.html else urlopen(URL, timeout=30).read(),
        args.pdf.read_bytes() if args.pdf else urlopen(PDF, timeout=30).read(),
    )
