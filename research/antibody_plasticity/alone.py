"""Extract the antibody-alone LTP control bars in Supplementary Figure 9."""

import argparse
import hashlib
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from source import points, table

URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10007750.1/40478_2023_1511_MOESM9_ESM.pdf"
DIGEST = "e6bf77b97e1e4b8579236c675417821de109421debeb2e2aeac79b567852d7d3"


def read(path, write):
    if not path.exists():
        with urlopen(URL, timeout=30) as response:
            content = response.read()
        assert hashlib.sha256(content).hexdigest() == DIGEST
        path.write_bytes(content)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / "s9.svg"
        subprocess.run(["pdftocairo", "-svg", str(path), str(svg)], check=True)
        paths = ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}path")
    bars, axis = [], []
    for p in paths:
        xy = points(p)
        (left, top), (right, bottom) = xy.min(axis=0), xy.max(axis=0)
        if (
            left > 310
            and 4 < right - left < 14
            and bottom - top > 45
            and 250 < bottom < 330
        ):
            bars.append((left, top, bottom))
        if 320 < left < 330 and right - left < 1 and 170 < bottom - top < 190:
            axis.append((top, bottom))
    assert len(bars) == 17 and len(axis) == 1
    top, zero = axis[0]
    design = [
        (ab, dose)
        for ab in [
            "buffer",
            "1C22",
            "SAR228810",
            "aducanumab",
            "bevacizumab",
            "bapineuzumab",
        ]
        for dose in ["vehicle", "3", "5"]
        if (ab, dose) != ("bapineuzumab", "5")
    ]
    out = pd.DataFrame(
        [
            (ab, dose, (base - y) * 400 / (zero - top))
            for (ab, dose), (_, y, base) in zip(design, sorted(bars))
        ],
        columns=["antibody", "arm", "fepsp_bar"],
    )
    out["difference_from_vehicle"] = out.fepsp_bar - out.antibody.map(
        out[out.arm == "vehicle"].set_index("antibody").fepsp_bar
    )
    table(out, "antibody_alone.csv", write)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    read(a.pdf, a.write)
