"""Extract vector marker centers and bar tops from Wang et al. Figure 6."""

import argparse
import hashlib
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://pmc-oa-opendata.s3.amazonaws.com/PMC10007750.1/PMC10007750.1.pdf"
DIGEST = "a0a12bfb4354e8a8277ed06c7a286350e853aa2cc03f70cde739013025ed69e5"
MOLECULES = ("1C22", "SAR228810", "aducanumab", "bevacizumab")
CAPTION = {
    "Br1": [[20, 9, 11, 5], [10, 6, 10, 10], [11, 5, 10, 7], [5, 6, 5]],
    "Br4": [[15, 15, 4, 8], [13, 5, 6, 11], [14, 4, 5, 9], [15, 5, 3, 9]],
}


def table(data, name, write):
    text = data.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(text)
    elif path.read_text() != text:
        raise ValueError(f"Replay differs for {name}")


def pdf(path):
    if not path.exists():
        with urlopen(URL, timeout=30) as response:
            content = response.read()
        assert hashlib.sha256(content).hexdigest() == DIGEST
        path.write_bytes(content)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST


def numbers(s):
    return np.array(
        [float(n) for n in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s)]
    )


def points(path):
    xy = numbers(path.attrib["d"]).reshape(-1, 2)
    if "transform" in path.attrib:
        a, b, c, d, x, y = numbers(path.attrib["transform"])
        xy = xy @ np.array([[a, b], [c, d]]) + [x, y]
    return xy


def extract(path, donor, write):
    pdf(path)
    with tempfile.TemporaryDirectory() as temp:
        svg = Path(temp) / "chart.svg"
        subprocess.run(
            ["pdftocairo", "-f", "15", "-l", "15", "-svg", str(path), str(svg)],
            check=True,
        )
        paths = ET.parse(svg).findall(".//{http://www.w3.org/2000/svg}path")
    bounds, axis_max = ((305, 437), 300) if donor == "Br1" else ((108, 240), 350)
    symbols, bars, axes = [], [], []
    for p in paths:
        xy = points(p)
        (left, top), (right, bottom) = xy.min(axis=0), xy.max(axis=0)
        if not (310 < left < 489 and bounds[0] < top < bounds[1]):
            continue
        width, height = right - left, bottom - top
        if 1.6 < width < 1.9 and 124 < height < 125:
            axes.append((top, bottom))
        if 5 < width < 9 and height > 12 and bottom > bounds[1] - 3:
            bars.append(((left + right) / 2, top, bottom))
        if p.get("fill", "none") != "none" and 1 < width < 5 and 1 < height < 5:
            # Prism uses the centroid for triangles and the midpoint for the
            # symmetric symbols. Store the full bounding box for inspection.
            center_y = (
                (top + 2 * bottom) / 3
                if len(np.unique(xy.round(2), axis=0)) == 3
                else (top + bottom) / 2
            )
            symbols.append(((left + right) / 2, center_y, left, right, top, bottom))
    assert len(axes) == 1
    hi, zero = axes[0]

    def scale(y):
        return (zero - y) * axis_max / (zero - hi)

    rows, summary = [], []
    bars.sort()
    assert len(bars) == (15 if donor == "Br1" else 16)
    blocks = [
        (m, arm)
        for m in MOLECULES
        for arm in ("vehicle", "challenge", "3", "5")
        if not (donor == "Br1" and m == "bevacizumab" and arm == "3")
    ]
    for i, ((x, bary, base), (m, arm)) in enumerate(zip(bars, blocks)):
        match = [s for s in symbols if abs(s[0] - x) < 0.2]
        assert match
        for j, (sx, sy, *bbox) in enumerate(match, 1):
            rows.append((donor, m, arm, j, sx, sy, scale(sy), *bbox))
        ns = CAPTION[donor][MOLECULES.index(m)]
        n = ns[
            3
            if arm == "5" and len(ns) == 4
            else {"vehicle": 0, "challenge": 1, "3": 2, "5": 2}[arm]
        ]
        summary.append(
            (
                donor,
                m,
                arm,
                len(match),
                n,
                (base - bary) * axis_max / (zero - hi),
                np.mean([scale(s[1]) for s in match]),
            )
        )
    assert len(rows) == len(symbols)
    table(
        pd.DataFrame(
            rows,
            columns=[
                "donor",
                "antibody",
                "arm",
                "marker",
                "x",
                "y",
                "fepsp",
                "left",
                "right",
                "top",
                "bottom",
            ],
        ),
        donor + "_markers.csv",
        write,
    )
    table(
        pd.DataFrame(
            summary,
            columns=[
                "donor",
                "antibody",
                "arm",
                "rendered_n",
                "caption_n",
                "bar",
                "marker_mean",
            ],
        ),
        donor + "_bars.csv",
        write,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pdf", type=Path)
    p.add_argument("donor", choices=CAPTION)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    extract(a.pdf, a.donor, a.write)
