"""Read all six pTau marker centers from the vector artwork of Figure 6D."""

import argparse
import hashlib
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

from source import record

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC6414424.1/mmc5.pdf"
SHA = "c21d53dcb037cf34ff73c400a0f0dda456eda59a09ed9a69ad89c6adcb699685"


def extract(data):
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Unexpected PDF edition")
    with tempfile.TemporaryDirectory() as temp:
        pdf = Path(temp) / "paper.pdf"
        svg = Path(temp) / "figure.svg"
        pdf.write_bytes(data)
        subprocess.run(
            ["pdftocairo", "-svg", "-f", "10", "-l", "10", str(pdf), str(svg)],
            check=True,
        )
        elements = ET.parse(svg).findall(".//{*}path")
    found = []
    for el in elements:
        d = el.get("d", "")
        if (
            el.get("transform")
            or not d.startswith("M ")
            or d.count("L") != 3
            or "Z" not in d
        ):
            continue
        xy = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", d.split("Z")[0])))
        xs, ys = xy[::2], xy[1::2]
        if not (
            len(xy) == 8
            and 83 < min(xs) < 130
            and 337 < min(ys) < 374
            and 1.85 < max(xs) - min(xs) < 1.92
            and 1.85 < max(ys) - min(ys) < 1.92
        ):
            continue
        x = (min(xs) + max(xs)) / 2
        y = (min(ys) + max(ys)) / 2
        # Tick centers from axes on PDF page 10, in cairo output points.
        log_nm = 2 + 3 * (x - 81.498) / (137.295 - 81.498)
        ratio = (375.150 - y) * 1.5 / (375.150 - 328.065)
        found.append(
            {
                "nominal_uM": round(10**log_nm / 1000, 3),
                "pTau_over_total_relative": round(ratio, 3),
            }
        )
    if len(found) != 6:
        raise ValueError("Expected six observed pTau means")
    return sorted(found, key=lambda v: v["nominal_uM"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pdf", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.pdf:
        data = a.pdf.read_bytes()
    else:
        with urlopen(URL, timeout=30) as r:
            data = r.read()
    record("neuron.json", extract(data), a.write)
