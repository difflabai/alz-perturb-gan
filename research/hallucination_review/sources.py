"""Re-read the two randomized arm tables from the ADAD symptom paper."""

import argparse
import csv
import hashlib
import io
import re
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC5378647.1/PMC5378647.1.xml"
SHA = "b15101833cd79f3304aeb1668809b1f4e74824ddedda0f28593ae84c7d478fbe"


def extract(raw):
    assert hashlib.sha256(raw).hexdigest() == SHA
    table = ET.fromstring(raw).find(".//table-wrap[@id='T2']")
    rows = [
        [re.sub(r"\s+", " ", "".join(c.itertext())).strip() for c in r]
        for r in table.findall(".//tr")
    ]
    matches = [i for i, r in enumerate(rows) if "Hallucination" in r]
    assert len(matches) == 2
    results = []
    for i in matches:
        assert rows[i][2] == "Absent" and rows[i + 1][0] == "Mild"
        selected = [rows[i + 1]]
        if rows[i + 2][0] == "Severe":
            selected.append(rows[i + 2])
        values = []
        for j in (0, 1):
            absent = [int(x) for x in rows[i][3 + j].split("/")]
            positive = [
                sum(pair)
                for pair in zip(
                    *[[int(x) for x in r[1 + j].split("/")] for r in selected],
                    strict=True,
                )
            ]
            values.extend([absent, positive])
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["arm", "hallucinations", "total", "relapse"])
        for j, (e, n) in enumerate(values):
            w.writerow(
                [["continue", "withdraw"][j // 2], ["absent", "present"][j % 2], n, e]
            )
        results.append(out.getvalue())
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--xml", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    if args.xml:
        raw = args.xml.read_bytes()
    else:
        with urlopen(URL, timeout=30) as stream:
            raw = stream.read()
    baseline, current = extract(raw)
    assert baseline == (ROOT / "development.csv").read_text()
    if args.write:
        (ROOT / "review.csv").write_text(current)
    else:
        assert (ROOT / "review.csv").read_text() == current
    print(
        "Verified both symptom classifications against the published ADAD arm counts."
    )
